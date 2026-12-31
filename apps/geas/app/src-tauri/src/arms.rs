// SPDX-License-Identifier: Apache-2.0
//! SO-101 arms: found on USB by the adapter's serial number, one worker thread per arm reading its six joints,
//! and stopped by Stop all (here in Rust, before the service is told).
//!
//! Stopping an arm does not drop it. It stops where it is, then each joint gives way slowly to whatever weight is on
//! it, and torque goes off once nothing moves any more. It never pushes: a joint only goes where its load takes it,
//! so no path to a rest pose is needed and it comes to rest on whatever is below. A second stop cuts the power.
//!
//! Nicknames and roles (leader or follower) are kept per adapter serial number in the app's data folder, so an arm
//! keeps its name whichever port it lands on. `GEAS_SIM_ARMS=2` adds two simulated arms (a leader and a follower)
//! for trying the app with no arm plugged in, and `GEAS_SIM_ARMS_MOVE=1` moves their joints end to end while torque
//! is off, so that calibration can be tried too.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use armature_core::arm_calibration::{Design, JointCal, Recorder};
use armature_core::feetech::{Bus, FakeBus, Physics, Servos, Vitals};
use geas_robot::servo::{self, Fit, PhysicalJoint, Sample};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// SO-101 servo ids, base to gripper.
pub const JOINTS: [(u8, &str); 6] = [
    (1, "shoulder_pan"), (2, "shoulder_lift"), (3, "elbow_flex"), (4, "wrist_flex"), (5, "wrist_roll"), (6, "gripper"),
];
const IDS: [u8; 6] = [1, 2, 3, 4, 5, 6];
const BAUD: u32 = 1_000_000;
/// Joint readings per second for each arm.
const READ_HZ: f64 = 50.0;
const TICKS_PER_RAD: f64 = 4096.0 / std::f64::consts::TAU;
/// USB makers of the serial chips on servo adapters: WCH (Waveshare, Hiwonder), Silicon Labs, FTDI. Nothing is
/// sent to any other device: a servo ping means something else to a printer or a dev board.
const ADAPTERS: [u16; 3] = [0x1A86, 0x10C4, 0x0403];
/// A test move is this fast: slow, but above the 0.085 rad/s where these servos stick and jerk.
const NUDGE_RAD_S: f64 = 0.3;
/// The largest test move, degrees.
const NUDGE_MAX_DEG: f64 = 10.0;
/// A joint this far behind its goal for `BLOCKED_TICKS` readings is blocked (26 degrees, 0.3 s). At full speed
/// a healthy one trails by about 13 degrees.
const BLOCKED: i32 = 300;
const BLOCKED_TICKS: u32 = 15;
/// Measuring: how far each joint swings to either side (12 degrees), and the least that is worth measuring.
const SWING: f64 = 0.21;
const SWING_MIN: f64 = 0.1;
/// Stricter than `BLOCKED` while measuring, where a healthy joint trails by 2 degrees: 9 degrees.
const BLOCKED_MEASURING: i32 = 100;
/// Readings that may go missing in a row while measuring.
const MISSED: u32 = 5;
/// How fast a stopped arm gives way to its own weight.
const LOWER_RAD_S: f64 = 0.5;
/// Down when no joint has moved more than `STILL` ticks (a quarter of a degree) for this long.
const STILL: i32 = 3;
const STILL_S: f64 = 1.0;
/// Torque goes off by then whatever happens.
const LOWER_MAX_S: f64 = 30.0;
/// The same when the app is closing.
const QUIT_MAX_S: f64 = 12.0;
/// A second stop this soon is the same press; after it, it cuts the power.
const SAME_PRESS: Duration = Duration::from_millis(700);
/// The gripper keeps hold of what it has until the arm is down.
const GRIPPER: usize = 5;

/// A serial port as a Feetech bus.
pub struct SerialBus(Box<dyn serialport::SerialPort>);

impl Bus for SerialBus {
    fn send(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        // Anything left over from an earlier reply would be read as this one's.
        let _ = self.0.clear(serialport::ClearBuffer::Input);
        self.0.write_all(bytes)?;
        self.0.flush()
    }

    fn recv(&mut self, buf: &mut [u8], timeout: Duration) -> std::io::Result<usize> {
        self.0.set_timeout(timeout.max(Duration::from_millis(1)))?;
        match self.0.read(buf) {
            Ok(n) => Ok(n),
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => Ok(0),
            Err(e) => Err(e),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Saved {
    #[serde(default)]
    pub nickname: String,
    #[serde(default)]
    pub role: Option<String>,
    /// Where each joint's ends and zero are, from calibrating by hand. The arm does not move without it.
    #[serde(default)]
    pub calibration: Option<Vec<JointCal>>,
    /// How each joint measured so far really moves, by name.
    #[serde(default)]
    pub servos: BTreeMap<String, Fit>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ArmState {
    /// The adapter's USB serial number (or `sim-…`): what the arm is known by.
    pub id: String,
    pub port: String,
    pub nickname: String,
    pub role: Option<String>,
    pub sim: bool,
    pub connected: bool,
    pub torque: bool,
    /// Present position of each joint in ticks (0..4095), base to gripper; null when a servo did not answer.
    pub joints: Vec<Option<u16>>,
    pub hz: f64,
    pub error: Option<String>,
    pub updated: f64,
    /// Volts, temperature, load and current of each joint, refreshed about once a second.
    pub vitals: Vec<Option<VitalsOut>>,
    pub calibrated: bool,
    /// Joint angles in degrees, zero as in the robot profile; only with a calibration.
    pub angles: Option<Vec<Option<f64>>>,
    /// Stopped and coming down slowly; torque goes off at the end.
    pub lowering: bool,
    /// Share of each joint's designed travel covered so far, while calibrating.
    pub calibrating: Option<Vec<f64>>,
    /// The joint being measured, and how much of the whole measurement is done (0 to 1).
    pub measuring: Option<(String, f64)>,
    pub servos: BTreeMap<String, Fit>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct VitalsOut {
    volts: f32,
    celsius: u8,
    load: f32,
    amps: f32,
}

impl From<Vitals> for VitalsOut {
    fn from(v: Vitals) -> Self {
        Self { volts: v.volts, celsius: v.celsius, load: v.load, amps: v.amps }
    }
}

type Reply<T> = Sender<Result<T, String>>;

enum Cmd {
    /// Off here means at once: the arm drops.
    Torque(bool, Reply<()>),
    /// Stop: hold, come down slowly, torque off. Answers at once with what is happening.
    Lower(Reply<String>),
    Goals(Vec<(u8, u16)>, Reply<()>),
    /// Move one joint by so many degrees, slowly, and back; answers with what was measured.
    Nudge(usize, f64, Reply<Value>),
    /// Swing these joints one after the other and record how they follow.
    Measure(Vec<usize>, Reply<Vec<Recording>>),
    CalStart(Reply<()>),
    CalFinish(Reply<Vec<JointCal>>),
    CalCancel,
    /// Come down, then end. Answers when torque is off.
    Quit(Reply<()>),
}

/// The six joints as designed, from the SO-101 robot profile.
fn design() -> (Vec<Design>, f64) {
    let r = geas_robot::built_in().into_iter().find(|r| r.id == "so101").expect("the SO-101 profile is built in");
    let speed = r.safety.max_joint_speed.expect("the SO-101 profile has a speed limit");
    (r.joints.iter().map(|j| Design { id: j.id.unwrap_or(0) as u8, name: j.name.clone(), min: j.min, max: j.max }).collect(), speed)
}

/// Goals the arm is being walked to while torque is on.
struct Motion {
    goal: [i32; 6],
    target: [i32; 6],
    /// Most a goal may change per reading.
    step: i32,
    behind: u32,
    nudge: Option<Nudge>,
    measure: Option<Measure>,
}

/// One joint's readings while it was measured.
#[derive(Clone, Debug, Serialize)]
pub struct Recording {
    joint: usize,
    samples: Vec<Sample>,
}

struct Measure {
    /// Joints and their swing (rad), the one being measured, and when it began.
    joints: Vec<(usize, f64)>,
    at: usize,
    since: f64,
    last: f64,
    start: [i32; 6],
    samples: Vec<Sample>,
    done: Vec<Recording>,
    missed: u32,
    reply: Reply<Vec<Recording>>,
}

/// A stopped arm on its way down.
struct Lowering {
    since: Instant,
    readings: u32,
    /// Where the arm last was when it moved, and for how many readings it has stayed there.
    pose: [i32; 6],
    still: u32,
    silent: u32,
}

struct Nudge {
    joint: usize,
    start: [i32; 6],
    out: Option<[i32; 6]>,
    settle: u32,
    reply: Reply<Value>,
}

impl Motion {
    fn at(pose: &[u16], step: i32) -> Self {
        let mut goal = [0; 6];
        goal.iter_mut().zip(pose).for_each(|(g, p)| *g = *p as i32);
        Self { goal, target: goal, step, behind: 0, nudge: None, measure: None }
    }

    /// Stop where the arm is now, and end a test move with `why`.
    fn freeze(&mut self, pos: &[i32; 6], why: &str) {
        (self.goal, self.target, self.behind) = (*pos, *pos, 0);
        if let Some(n) = self.nudge.take() {
            let _ = n.reply.send(Err(why.to_string()));
        }
        if let Some(m) = self.measure.take() {
            let _ = m.reply.send(Err(why.to_string()));
        }
    }
}

struct Handle {
    state: Arc<Mutex<ArmState>>,
    tx: Sender<Cmd>,
}

pub struct Arms {
    arms: Mutex<BTreeMap<String, Handle>>,
    latched: Arc<AtomicBool>,
    file: PathBuf,
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

struct Worker<B: Bus> {
    servos: Servos<B>,
    state: Arc<Mutex<ArmState>>,
    latched: Arc<AtomicBool>,
    design: Vec<Design>,
    max_step: i32,
    cal: Option<Vec<JointCal>>,
    motion: Option<Motion>,
    recorder: Option<Recorder>,
    offsets: Vec<i16>,
    lowering: Option<Lowering>,
    /// Seconds, at the latest reading.
    now: f64,
}

impl<B: Bus> Worker<B> {
    fn torque(&mut self, on: bool) -> Result<(), String> {
        if on {
            if self.latched.load(Ordering::SeqCst) {
                return Err("Stop all is on: reset it before turning torque on".into());
            }
            if self.recorder.is_some() {
                return Err("Finish or cancel the calibration first".into());
            }
            self.lowering = None;
            let pose = self.servos.hold(&IDS).map_err(|e| format!("{e}. Torque is off"))?;
            self.motion = Some(Motion::at(&pose, self.max_step));
        } else {
            if let Some(m) = self.motion.as_mut() {
                let g = m.goal;
                m.freeze(&g, "Torque went off during the move");
            }
            self.motion = None;
            self.servos.set_torque(&IDS, false).map_err(|e| e.to_string())?;
            self.lowering = None;
        }
        self.state.lock().unwrap().torque = on;
        Ok(())
    }

    /// Stop. The arm holds where it is and starts coming down; a second stop cuts the power.
    fn lower(&mut self) -> Result<String, String> {
        if let Some(l) = &self.lowering {
            if l.since.elapsed() < SAME_PRESS {
                return Ok("coming down slowly".into());
            }
            return self.torque(false).map(|_| "power cut: torque off".into());
        }
        let Some(m) = self.motion.as_mut() else {
            return self.torque(false).map(|_| "torque off".into());
        };
        // Where it is now, not where it was going: that takes the push out of a joint pressing on something.
        let mut pose = m.goal;
        if let Ok(p) = self.servos.positions(&IDS) {
            pose.iter_mut().zip(p).for_each(|(g, p)| if let Some(p) = p { *g = p as i32 });
        }
        m.freeze(&pose, "Stopped during the move");
        m.step = self.max_step;
        self.lowering = Some(Lowering { since: Instant::now(), readings: 0, pose, still: 0, silent: 0 });
        self.send_goals();
        Ok("holding, then coming down slowly. Stop again to cut the power".into())
    }

    /// One reading further down. Each goal follows its joint, no faster than `LOWER_RAD_S`, so the joint gives way to
    /// its load at that speed and stays put where there is none.
    fn lower_step(&mut self, read: &[Option<u16>]) -> Option<String> {
        let l = self.lowering.as_mut()?;
        l.readings += 1;
        let mut done = l.readings as f64 > LOWER_MAX_S * READ_HZ;
        match self.motion.as_mut() {
            // Torque off did not get through to every servo last time: again.
            None => done = true,
            Some(_) if read.len() != 6 || read.iter().any(|p| p.is_none()) => {
                l.silent += 1;
                done |= l.silent > BLOCKED_TICKS;
            }
            Some(m) => {
                l.silent = 0;
                let step = (LOWER_RAD_S * TICKS_PER_RAD / READ_HZ) as i32;
                let mut pos = [0; 6];
                pos.iter_mut().zip(read).for_each(|(p, r)| *p = r.unwrap() as i32);
                for j in 0..GRIPPER {
                    m.goal[j] += (pos[j] - m.goal[j]).clamp(-step, step);
                }
                m.target = m.goal;
                if (0..GRIPPER).any(|j| (pos[j] - l.pose[j]).abs() > STILL) {
                    (l.pose, l.still) = (pos, 0);
                } else {
                    l.still += 1;
                }
                done |= l.still as f64 >= STILL_S * READ_HZ;
            }
        }
        if done {
            return self.torque(false).err();
        }
        self.send_goals();
        None
    }

    /// The motion and calibration, if the arm may move at all.
    fn movable(&mut self) -> Result<(&mut Motion, &[JointCal]), String> {
        if self.latched.load(Ordering::SeqCst) {
            return Err("Stop all is on".into());
        }
        if self.lowering.is_some() {
            return Err("The arm is stopped and coming down".into());
        }
        let cal = self.cal.as_deref().ok_or("Calibrate this arm before moving it")?;
        let m = self.motion.as_mut().ok_or("Torque is off")?;
        if m.nudge.is_some() {
            return Err("A test move is running".into());
        }
        if m.measure.is_some() {
            return Err("The arm is being measured".into());
        }
        Ok((m, cal))
    }

    /// New targets, all or none: one bad value refuses the lot.
    fn goals(&mut self, goals: &[(u8, u16)]) -> Result<(), String> {
        let (m, cal) = self.movable()?;
        let mut target = m.target;
        for &(id, ticks) in goals {
            let j = IDS.iter().position(|i| *i == id).ok_or_else(|| format!("no servo {id}"))?;
            target[j] = cal[j].check(ticks as f64)? as i32;
        }
        m.target = target;
        Ok(())
    }

    fn nudge(&mut self, joint: usize, deg: f64, reply: Reply<Value>) {
        let r = (|| {
            if joint >= 6 || !(deg.abs() >= 1.0 && deg.abs() <= NUDGE_MAX_DEG) {
                return Err(format!("A test move is 1 to {NUDGE_MAX_DEG} degrees on one joint"));
            }
            let (m, cal) = self.movable()?;
            let to = cal[joint].check(m.goal[joint] as f64 + deg.to_radians() * TICKS_PER_RAD)?;
            m.step = (NUDGE_RAD_S * TICKS_PER_RAD / READ_HZ).round() as i32;
            let start = m.goal;
            m.target[joint] = to as i32;
            m.nudge = Some(Nudge { joint, start, out: None, settle: 0, reply: reply.clone() });
            Ok(())
        })();
        if let Err(e) = r {
            let _ = reply.send(Err(e));
        }
    }

    fn measure(&mut self, joints: Vec<usize>, reply: Reply<Vec<Recording>>) {
        let now = self.now;
        let r = (|| {
            if joints.is_empty() || joints.iter().any(|j| *j >= 6) {
                return Err("Choose at least one joint".into());
            }
            let (m, cal) = self.movable()?;
            let mut no = vec![];
            let joints: Vec<(usize, f64)> = joints.iter().map(|&j| {
                let (c, g) = (&cal[j], m.goal[j]);
                // 3 degrees clear of its ends.
                let room = (g - c.range_min as i32).min(c.range_max as i32 - g) - 34;
                let swing = (room as f64 / TICKS_PER_RAD).min(SWING);
                if swing < SWING_MIN {
                    no.push(format!("{} is too close to one of its ends. Move it towards the middle", JOINTS[j].1));
                }
                (j, swing)
            }).collect();
            if !no.is_empty() {
                return Err(no.join("\n"));
            }
            m.measure = Some(Measure { joints, at: 0, since: now, last: now, start: m.goal, samples: vec![], done: vec![], missed: 0, reply: reply.clone() });
            Ok(())
        })();
        if let Err(e) = r {
            let _ = reply.send(Err(e));
        }
    }

    /// One reading of a measurement: record it, and send the goal for the time it is now.
    fn measure_step(&mut self, read: &[Option<u16>]) -> Option<String> {
        let now = self.now;
        let q: Vec<f64> = self.cal.iter().flatten().zip(read).map(|(c, t)| t.map_or(0.0, |t| c.angle(t))).collect();
        let m = self.motion.as_mut()?;
        let me = m.measure.as_mut()?;
        let mut pos = m.goal;
        if read.len() != 6 || read.iter().any(|p| p.is_none()) {
            me.missed += 1;
            if me.missed > MISSED {
                m.freeze(&pos, "A servo stopped answering while it was measured");
            }
            return None;
        }
        me.missed = 0;
        pos.iter_mut().zip(read).for_each(|(p, r)| *p = r.unwrap() as i32);
        if now - me.last > 0.25 {
            m.freeze(&pos, "The computer paused during the measurement. Measure again");
            self.send_goals();
            return None;
        }
        me.last = now;
        let behind = (0..6).find(|&j| (m.goal[j] - pos[j]).abs() > BLOCKED_MEASURING);
        m.behind = if behind.is_some() { m.behind + 1 } else { 0 };
        if let (Some(j), true) = (behind, m.behind > BLOCKED_TICKS) {
            let why = format!("{} is blocked or overloaded: the arm stopped where it is", JOINTS[j].1);
            m.freeze(&pos, &why);
            self.send_goals();
            return Some(why);
        }
        let (j, swing) = me.joints[me.at];
        match servo::sweep_at(now - me.since, swing) {
            Some((sweep, off)) => {
                m.goal[j] = me.start[j] + (off * TICKS_PER_RAD).round() as i32;
                me.samples.push(Sample { sweep, t: now - me.since, ticks: pos[j] as f64, goal: m.goal[j] as f64, arm_cm: servo::so101_moment_arm(j, &q) });
            }
            None => {
                m.goal[j] = me.start[j];
                me.done.push(Recording { joint: j, samples: std::mem::take(&mut me.samples) });
                (me.at, me.since) = (me.at + 1, now);
                if me.at == me.joints.len() {
                    let me = m.measure.take().unwrap();
                    let _ = me.reply.send(Ok(me.done));
                }
            }
        }
        m.target = m.goal;
        self.send_goals();
        None
    }

    fn measuring(&self) -> Option<(String, f64)> {
        let me = self.motion.as_ref()?.measure.as_ref()?;
        let (j, swing) = me.joints[me.at];
        let share = ((self.now - me.since) / servo::sweep_seconds(swing)).min(1.0);
        Some((JOINTS[j].1.to_string(), (me.at as f64 + share) / me.joints.len() as f64))
    }

    fn cal_start(&mut self) -> Result<(), String> {
        if self.motion.is_some() {
            return Err("Hold the arm and turn torque off first: calibration is done by hand".into());
        }
        self.offsets = IDS.iter().map(|&i| self.servos.offset(i).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
        self.recorder = Some(Recorder::new(6));
        Ok(())
    }

    /// Walk the goals one step nearer their targets, or stop if a joint is silent or blocked.
    fn advance(&mut self, read: &[Option<u16>]) -> Option<String> {
        if self.lowering.is_some() {
            return self.lower_step(read);
        }
        if self.motion.as_ref().is_some_and(|m| m.measure.is_some()) {
            return self.measure_step(read);
        }
        let max = self.max_step;
        let m = self.motion.as_mut()?;
        let mut pos = m.goal;
        if read.len() != 6 || read.iter().any(|p| p.is_none()) {
            // Goals stay where they are until every joint answers again.
            m.target = m.goal;
            m.freeze(&pos, "A servo stopped answering during the move");
            return None;
        }
        pos.iter_mut().zip(read).for_each(|(p, r)| *p = r.unwrap() as i32);
        let behind = (0..6).find(|&j| (m.goal[j] - pos[j]).abs() > BLOCKED);
        m.behind = if behind.is_some() { m.behind + 1 } else { 0 };
        if let (Some(j), true) = (behind, m.behind > BLOCKED_TICKS) {
            let why = format!("{} is blocked or overloaded: the arm stopped where it is", JOINTS[j].1);
            m.freeze(&pos, &why);
            m.step = max;
            self.send_goals();
            return Some(why);
        }
        if m.goal != m.target {
            for (g, t) in m.goal.iter_mut().zip(m.target) {
                *g += (t - *g).clamp(-m.step, m.step);
            }
            self.send_goals();
        } else if let Some(n) = m.nudge.as_mut() {
            n.settle += 1;
            if n.settle as f64 >= 0.5 * READ_HZ {
                let deg = |a: i32, b: i32| ((a - b) as f64 / TICKS_PER_RAD).to_degrees();
                match n.out {
                    None => {
                        (n.out, n.settle) = (Some(pos), 0);
                        m.target = n.start;
                    }
                    Some(out) => {
                        let n = m.nudge.take().unwrap();
                        let j = n.joint;
                        let other = (0..6).filter(|&k| k != j).map(|k| deg(out[k], n.start[k]).abs()).fold(0.0, f64::max);
                        let _ = n.reply.send(Ok(json!({ "joint": JOINTS[j].1, "moved_deg": deg(out[j], n.start[j]),
                            "came_back_within_deg": deg(pos[j], n.start[j]).abs(), "largest_other_joint_deg": other })));
                        m.step = max;
                    }
                }
            }
        }
        None
    }

    fn send_goals(&mut self) {
        if let Some(m) = &self.motion {
            let g: Vec<(u8, u16)> = IDS.iter().zip(m.goal).map(|(i, t)| (*i, t.clamp(0, 4095) as u16)).collect();
            let _ = self.servos.goals(&g, 0);
        }
    }

    fn run(mut self, rx: Receiver<Cmd>) {
        let period = Duration::from_secs_f64(1.0 / READ_HZ);
        let begin = Instant::now();
        let mut last = Instant::now();
        let mut blocked: Option<String> = None;
        let mut quit: Option<Reply<()>> = None;
        for tick in 0usize.. {
            let start = Instant::now();
            loop {
                match rx.try_recv() {
                    Ok(Cmd::Torque(on, reply)) => {
                        blocked = None;
                        let _ = reply.send(self.torque(on));
                    }
                    Ok(Cmd::Lower(reply)) => {
                        blocked = None;
                        let _ = reply.send(self.lower());
                    }
                    Ok(Cmd::Goals(goals, reply)) => {
                        let r = self.goals(&goals);
                        if r.is_ok() {
                            blocked = None;
                        }
                        let _ = reply.send(r);
                    }
                    Ok(Cmd::Nudge(j, deg, reply)) => {
                        blocked = None;
                        self.nudge(j, deg, reply);
                    }
                    Ok(Cmd::Measure(joints, reply)) => {
                        blocked = None;
                        self.measure(joints, reply);
                    }
                    Ok(Cmd::CalStart(reply)) => {
                        let _ = reply.send(self.cal_start());
                    }
                    Ok(Cmd::CalFinish(reply)) => {
                        let r = match &self.recorder {
                            None => Err("Calibration has not been started".to_string()),
                            Some(r) => r.finish(&self.design, &self.offsets).map_err(|no| no.join("\n")),
                        };
                        if let Ok(c) = &r {
                            (self.cal, self.recorder) = (Some(c.clone()), None);
                        }
                        let _ = reply.send(r);
                    }
                    Ok(Cmd::CalCancel) => self.recorder = None,
                    Ok(Cmd::Quit(reply)) => {
                        if self.lowering.is_none() {
                            let _ = self.lower();
                        }
                        if let Some(l) = &mut self.lowering {
                            l.readings = l.readings.max(((LOWER_MAX_S - QUIT_MAX_S) * READ_HZ) as u32);
                        }
                        quit = Some(reply);
                    }
                    Err(mpsc::TryRecvError::Disconnected) if quit.is_none() => {
                        let _ = self.torque(false);
                        return;
                    }
                    Err(_) => break,
                }
            }
            if let (Some(reply), None) = (&quit, &self.lowering) {
                let _ = reply.send(Ok(()));
                return;
            }
            let read = self.servos.positions(&IDS);
            self.now = begin.elapsed().as_secs_f64();
            // One servo's vitals every few readings, so each is about a second old at most.
            let vital = (tick % 8 == 0).then(|| (tick / 8) % 6).map(|j| (j, self.servos.vitals(IDS[j]).ok()));
            let none = vec![None; 6];
            if let Some(why) = self.advance(read.as_ref().unwrap_or(&none)) {
                blocked = Some(why);
            }
            if let (Some(r), Ok(p)) = (self.recorder.as_mut(), &read) {
                r.add(p);
            }
            {
                let mut s = self.state.lock().unwrap();
                match read {
                    Ok(j) => {
                        s.connected = j.iter().any(|x| x.is_some());
                        s.error = if j.iter().all(|x| x.is_some()) { blocked.clone() } else {
                            let missing: Vec<&str> = JOINTS.iter().zip(&j).filter(|(_, v)| v.is_none()).map(|((_, n), _)| *n).collect();
                            Some(format!("no answer from {}", missing.join(", ")))
                        };
                        s.joints = j;
                    }
                    Err(e) => {
                        s.connected = false;
                        s.error = Some(e.to_string());
                    }
                }
                if let Some((j, v)) = vital {
                    s.vitals[j] = v.map(Into::into);
                }
                s.lowering = self.lowering.is_some();
                s.measuring = self.measuring();
                s.calibrated = self.cal.is_some();
                s.angles = self.cal.as_ref().filter(|_| s.joints.len() == 6)
                    .map(|c| c.iter().zip(&s.joints).map(|(c, t)| t.map(|t| c.angle(t).to_degrees())).collect());
                s.calibrating = self.recorder.as_ref().map(|r| r.progress(&self.design));
                let dt = last.elapsed().as_secs_f64();
                s.hz = if dt > 0.0 { (0.8 * s.hz + 0.2 / dt * 1.0).min(1000.0) } else { s.hz };
                s.updated = now();
                last = Instant::now();
                if s.error.as_deref().is_some_and(|e| e.contains("serial port")) {
                    return; // Unplugged: the next scan finds it again.
                }
            }
            if let Some(rest) = period.checked_sub(start.elapsed()) {
                std::thread::sleep(rest);
            }
        }
    }
}

/// A simulated SO-101 with motors, friction and weight, read one reading late.
fn sim_physics() -> Physics {
    let mut joints: Vec<PhysicalJoint> = design().0.iter().zip([0.09, 0.08, 0.1, 0.06, 0.06, 0.05]).map(|(d, friction)| {
        let half = (d.max - d.min) / 2.0 * TICKS_PER_RAD;
        PhysicalJoint { friction, ..PhysicalJoint::new(2048.0, (2048.0 - half, 2048.0 + half)) }
    }).collect();
    let mut shown = vec![None; 6];
    Box::new(move |now| {
        for (k, (j, (_, at))) in joints.iter_mut().zip(now).enumerate() {
            // Moved by hand since: carry on from there.
            if shown[k] != Some(*at) {
                (j.x, j.v) = (*at as f64, 0.0);
            }
        }
        let q: Vec<f64> = joints.iter().map(|j| (j.x - 2048.0) / TICKS_PER_RAD).collect();
        for (k, (j, (goal, _))) in joints.iter_mut().zip(now).enumerate() {
            let was = j.x.round() as u16;
            j.step(goal.map(|g| g as f64), servo::so101_moment_arm(k, &q), 1.0 / READ_HZ);
            shown[k] = Some(was);
        }
        shown.iter().map(|s| s.unwrap()).collect()
    })
}

impl Arms {
    pub fn new(data_dir: PathBuf) -> Self {
        let a = Self { arms: Mutex::new(BTreeMap::new()), latched: Arc::new(AtomicBool::new(false)), file: data_dir.join("arms.json") };
        let n: usize = std::env::var("GEAS_SIM_ARMS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        for i in 0..n.min(8) {
            let id = format!("sim-{}", i + 1);
            let mut bus = FakeBus::new(&IDS);
            bus.by_hand = std::env::var_os("GEAS_SIM_ARMS_MOVE").is_some();
            bus.physics = Some(sim_physics());
            for (k, id) in IDS.iter().enumerate() {
                bus.set_position(*id, 1800 + 100 * k as u16);
            }
            a.start(id, "simulated".into(), true, Servos::new(bus), if i % 2 == 0 { "leader" } else { "follower" });
        }
        a
    }

    fn saved(&self) -> BTreeMap<String, Saved> {
        std::fs::read_to_string(&self.file).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }

    fn save(&self, id: &str, f: impl FnOnce(&mut Saved)) -> Result<Saved, String> {
        let mut all = self.saved();
        let e = all.entry(id.to_string()).or_default();
        f(e);
        let out = e.clone();
        if let Some(dir) = self.file.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        std::fs::write(&self.file, serde_json::to_string_pretty(&all).unwrap()).map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn start<B: Bus + 'static>(&self, id: String, port: String, sim: bool, mut servos: Servos<B>, default_role: &str) {
        let saved = self.saved().remove(&id).unwrap_or_default();
        // A calibration holds only while the servos keep the offsets it was made with.
        let cal = saved.calibration.filter(|c| c.len() == 6 && c.iter().all(|j| servos.offset(j.id).is_ok_and(|o| o == j.homing_offset)));
        let servos_fit = if cal.is_some() { saved.servos } else { BTreeMap::new() };
        let (design, speed) = design();
        let n = self.arms.lock().unwrap().len() + 1;
        let state = Arc::new(Mutex::new(ArmState {
            nickname: if saved.nickname.is_empty() { format!("Arm {n}") } else { saved.nickname },
            role: saved.role.or_else(|| (!default_role.is_empty()).then(|| default_role.to_string())),
            id: id.clone(), port, sim, connected: false, torque: false, joints: vec![None; 6], hz: 0.0, error: None, updated: 0.0,
            vitals: vec![None; 6], calibrated: cal.is_some(), angles: None, lowering: false, calibrating: None, measuring: None, servos: servos_fit,
        }));
        let (tx, rx) = mpsc::channel();
        let w = Worker { servos, state: state.clone(), latched: self.latched.clone(), design, cal, motion: None, recorder: None,
            max_step: (speed * TICKS_PER_RAD / READ_HZ) as i32, offsets: Vec::new(), lowering: None, now: 0.0 };
        std::thread::Builder::new().name(format!("arm-{id}")).spawn(move || w.run(rx)).ok();
        self.arms.lock().unwrap().insert(id, Handle { state, tx });
    }

    /// Look for arms on USB serial ports not already in use, and start a worker for each that answers as an SO-101.
    pub fn scan(&self) -> Vec<Value> {
        let mut found = Vec::new();
        // Workers whose port went away have ended: forget them so the arm can be found again.
        self.arms.lock().unwrap().retain(|_, h| {
            let s = h.state.lock().unwrap();
            s.sim || !(s.error.as_deref().is_some_and(|e| e.contains("serial port")))
        });
        let ports = serialport::available_ports().unwrap_or_default();
        for p in ports {
            let serialport::SerialPortType::UsbPort(usb) = &p.port_type else { continue };
            // On macOS each device shows as /dev/tty.* and /dev/cu.*; the cu.* one does not wait for carrier detect.
            if cfg!(target_os = "macos") && p.port_name.starts_with("/dev/tty.") {
                continue;
            }
            let id = usb.serial_number.clone().filter(|s| !s.is_empty()).unwrap_or_else(|| p.port_name.clone());
            if self.arms.lock().unwrap().contains_key(&id) {
                continue;
            }
            if !ADAPTERS.contains(&usb.vid) {
                found.push(json!({ "port": p.port_name, "id": id, "result": "skipped: not a servo adapter Geas knows",
                                   "vid": usb.vid, "pid": usb.pid, "product": usb.product }));
                continue;
            }
            let Ok(port) = serialport::new(&p.port_name, BAUD).timeout(Duration::from_millis(20)).open() else {
                found.push(json!({ "port": p.port_name, "id": id, "result": "could not open (in use by another program?)" }));
                continue;
            };
            let mut servos = Servos::new(SerialBus(port));
            let answering = IDS.iter().filter(|i| servos.ping(**i).unwrap_or(false)).count();
            if answering >= 4 {
                self.start(id.clone(), p.port_name.clone(), false, servos, "");
                found.push(json!({ "port": p.port_name, "id": id, "result": format!("SO-101, {answering} of 6 servos answer") }));
            } else {
                found.push(json!({ "port": p.port_name, "id": id, "result": format!("not an SO-101 ({answering} servos answer at 1 Mbps)"),
                                   "vid": usb.vid, "pid": usb.pid, "product": usb.product }));
            }
        }
        found
    }

    pub fn list(&self) -> Vec<ArmState> {
        self.arms.lock().unwrap().values().map(|h| h.state.lock().unwrap().clone()).collect()
    }

    fn handle_tx(&self, id: &str) -> Result<Sender<Cmd>, String> {
        self.arms.lock().unwrap().get(id).map(|h| h.tx.clone()).ok_or_else(|| format!("no arm {id}"))
    }

    fn ask<T>(&self, id: &str, wait_s: u64, cmd: impl FnOnce(Reply<T>) -> Cmd) -> Result<T, String> {
        let (tx, rx) = mpsc::channel();
        self.handle_tx(id)?.send(cmd(tx)).map_err(|_| "the arm's worker has stopped".to_string())?;
        rx.recv_timeout(Duration::from_secs(wait_s)).map_err(|_| "the arm did not answer in time".to_string())?
    }

    /// Stop one arm: it comes down slowly, then torque goes off. Again while it does: the power is cut.
    pub fn lower(&self, id: &str) -> Result<String, String> {
        self.ask(id, 3, Cmd::Lower)
    }

    /// Torque on holds the pose the arm is in; off is at once, so the arm drops.
    pub fn torque(&self, id: &str, on: bool) -> Result<(), String> {
        self.ask(id, 3, |r| Cmd::Torque(on, r))
    }

    /// Walk the arm to these ticks at no more than its profile's speed. Refused whole if any is out of range.
    #[allow(dead_code)] // Teleoperation, the next stage, is its first caller outside the tests.
    pub fn goals(&self, id: &str, goals: Vec<(u8, u16)>) -> Result<(), String> {
        self.ask(id, 2, |r| Cmd::Goals(goals, r))
    }

    /// Move one joint a few degrees and back, and report what the encoders saw.
    pub fn nudge(&self, id: &str, joint: usize, deg: f64) -> Result<Value, String> {
        self.ask(id, 10, |r| Cmd::Nudge(joint, deg, r))
    }

    /// Swing these joints slowly, fit how each one really moves, and keep the numbers with the arm. Takes about half
    /// a minute a joint. The readings go to the data folder too, so they can be fitted again.
    pub fn measure(&self, id: &str, joints: Vec<usize>) -> Result<BTreeMap<String, Fit>, String> {
        let most = joints.len() as f64 * servo::sweep_seconds(SWING) + 10.0;
        let recordings = self.ask(id, most as u64, |r| Cmd::Measure(joints, r))?;
        let (_, speed) = design();
        let fits = std::thread::scope(|s| {
            let work: Vec<_> = recordings.iter().map(|r| s.spawn(move || servo::fit(&r.samples, speed))).collect();
            work.into_iter().zip(&recordings).map(|(w, r)| {
                let name = JOINTS[r.joint].1;
                Ok((name.to_string(), w.join().map_err(|_| "the fit failed")?.map_err(|e| format!("{name}: {e}"))?))
            }).collect::<Result<BTreeMap<_, _>, String>>()
        });
        let folder = self.file.with_file_name("arm-measurements");
        let plain: String = id.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
        let file = folder.join(format!("{plain}-{}.json", now() as u64));
        let text = json!({ "arm": id, "calibration": self.saved().get(id).and_then(|s| s.calibration.clone()),
            "joints": JOINTS.map(|j| j.1), "recordings": recordings, "fits": fits.as_ref().ok() }).to_string();
        std::fs::create_dir_all(&folder).and_then(|_| std::fs::write(&file, text)).map_err(|e| format!("could not save the readings: {e}"))?;
        let fits = fits?;
        let all = self.save(id, |s| s.servos.extend(fits.clone()))?.servos;
        if let Some(h) = self.arms.lock().unwrap().get(id) {
            h.state.lock().unwrap().servos = all;
        }
        Ok(fits)
    }

    pub fn calibrate(&self, id: &str, step: &str) -> Result<(), String> {
        match step {
            "start" => self.ask(id, 3, Cmd::CalStart),
            "cancel" => self.handle_tx(id)?.send(Cmd::CalCancel).map_err(|_| "the arm's worker has stopped".into()),
            "finish" => {
                let cal = self.ask(id, 3, Cmd::CalFinish)?;
                self.save(id, |s| s.calibration = Some(cal)).map(|_| ())
            }
            _ => Err("start, finish or cancel".into()),
        }
    }

    pub fn rename(&self, id: &str, nickname: &str) -> Result<(), String> {
        let n = nickname.trim();
        if n.is_empty() || n.chars().count() > 40 {
            return Err("A nickname is 1 to 40 characters".into());
        }
        self.save(id, |s| s.nickname = n.to_string())?;
        if let Some(h) = self.arms.lock().unwrap().get(id) {
            h.state.lock().unwrap().nickname = n.to_string();
        }
        Ok(())
    }

    pub fn set_role(&self, id: &str, role: Option<String>) -> Result<(), String> {
        if role.as_deref().is_some_and(|r| r != "leader" && r != "follower") {
            return Err("A role is leader or follower".into());
        }
        self.save(id, |s| s.role = role.clone())?;
        if let Some(h) = self.arms.lock().unwrap().get(id) {
            h.state.lock().unwrap().role = role;
        }
        Ok(())
    }

    /// Stop all: latch, then every arm at once stops, comes down and lets go; a second one cuts the power. Answers as
    /// soon as they have stopped, in the shape the service's stop log takes.
    pub fn stop_all(&self) -> Vec<Value> {
        self.latched.store(true, Ordering::SeqCst);
        let handles: Vec<(String, String, Sender<Cmd>)> = self.arms.lock().unwrap().iter()
            .map(|(id, h)| (id.clone(), h.state.lock().unwrap().nickname.clone(), h.tx.clone())).collect();
        let waits: Vec<_> = handles.into_iter().map(|(id, name, tx)| {
            let (rtx, rrx) = mpsc::channel();
            let sent = tx.send(Cmd::Lower(rtx)).is_ok();
            (id, name, sent, rrx)
        }).collect();
        waits.into_iter().map(|(id, name, sent, rrx)| {
            let r = if !sent { Err("worker stopped".to_string()) } else {
                rrx.recv_timeout(Duration::from_secs(2)).unwrap_or_else(|_| Err("no answer in 2 s".into()))
            };
            json!({ "id": format!("arm-{id}"), "name": name, "ok": r.is_ok(),
                    "result": r.unwrap_or_else(|e| e) })
        }).collect()
    }

    /// Stop all was reset: torque may come back on (by a button that says so; nothing turns on by itself).
    pub fn release(&self) {
        self.latched.store(false, Ordering::SeqCst);
    }

    pub fn latched(&self) -> bool {
        self.latched.load(Ordering::SeqCst)
    }

    /// Bring every arm down and wait for it: closing the app must not drop an arm.
    pub fn shutdown(&self) {
        let waits: Vec<_> = self.arms.lock().unwrap().values().filter_map(|h| {
            let (tx, rx) = mpsc::channel();
            h.tx.send(Cmd::Quit(tx)).ok().map(|_| rx)
        }).collect();
        let end = Instant::now() + Duration::from_secs_f64(QUIT_MAX_S + 5.0);
        for rx in waits {
            let _ = rx.recv_timeout(end.saturating_duration_since(Instant::now()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The simulated arms are switched on by environment variables, which the tests share.
    static ENV: Mutex<()> = Mutex::new(());

    fn sim_arms(n: usize) -> (Arms, PathBuf) {
        let dir = std::env::temp_dir().join(format!("geas-arms-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::env::set_var("GEAS_SIM_ARMS", n.to_string());
        let a = Arms::new(dir.clone());
        std::env::remove_var("GEAS_SIM_ARMS");
        (a, dir)
    }

    #[test]
    fn simulated_arms_read_stop_and_keep_names() {
        let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let (arms, dir) = sim_arms(2);
        std::thread::sleep(Duration::from_millis(150));
        let l = arms.list();
        assert_eq!(l.len(), 2);
        assert!(l.iter().all(|a| a.connected && a.joints.iter().all(|j| j.is_some())));
        assert_eq!(l[0].role.as_deref(), Some("leader"));
        arms.torque("sim-2", true).unwrap();
        assert!(arms.goals("sim-2", vec![(1, 2100)]).unwrap_err().contains("Calibrate"));
        // Stop all: the arm with torque on comes down, then lets go; no torque until released.
        let r = arms.stop_all();
        assert!(r.iter().all(|x| x["ok"] == true));
        assert!(r[0]["result"] == "torque off" && r[1]["result"].as_str().unwrap().contains("coming down"), "{r:?}");
        std::thread::sleep(Duration::from_millis(100));
        assert!(arms.list()[1].lowering && arms.list()[1].torque);
        std::thread::sleep(SAME_PRESS);
        assert!(arms.list()[1].torque);
        assert_eq!(arms.stop_all()[1]["result"], "power cut: torque off");
        assert!(!arms.list()[1].torque);
        assert!(arms.torque("sim-2", true).is_err());
        arms.release();
        arms.torque("sim-2", true).unwrap();
        // Nicknames are kept by id.
        arms.rename("sim-1", "Lab leader A").unwrap();
        let saved: BTreeMap<String, Saved> = serde_json::from_str(&std::fs::read_to_string(dir.join("arms.json")).unwrap()).unwrap();
        assert_eq!(saved["sim-1"].nickname, "Lab leader A");
        assert!(arms.rename("sim-1", " ").is_err());
        assert!(arms.set_role("sim-1", Some("boss".into())).is_err());
        arms.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A worker on a simulated arm whose joints read `pose`, stepped by hand.
    fn worker_at(pose: [u16; 6], cal: bool) -> Worker<FakeBus> {
        let mut bus = FakeBus::new(&IDS);
        IDS.iter().zip(pose).for_each(|(i, p)| bus.set_position(*i, p));
        let (d, _) = design();
        let cal = cal.then(|| d.iter().map(|d| JointCal { id: d.id, name: d.name.clone(), range_min: 1000, range_max: 3000,
            zero: 2000, homing_offset: 0 }).collect());
        let state = Arc::new(Mutex::new(ArmState { id: "t".into(), port: String::new(), nickname: String::new(), role: None, sim: true,
            connected: true, torque: false, joints: vec![None; 6], hz: 0.0, error: None, updated: 0.0, vitals: vec![None; 6],
            calibrated: false, angles: None, lowering: false, calibrating: None, measuring: None, servos: BTreeMap::new() }));
        Worker { servos: Servos::new(bus), state, latched: Arc::new(AtomicBool::new(false)), design: d, max_step: 36, cal,
            motion: None, recorder: None, offsets: vec![], lowering: None, now: 0.0 }
    }

    fn step(w: &mut Worker<FakeBus>) -> Option<String> {
        let r = w.servos.positions(&IDS).unwrap();
        w.now += 1.0 / READ_HZ;
        w.advance(&r)
    }

    #[test]
    fn the_profile_matches_the_servo_ids() {
        let (d, speed) = design();
        assert!(d.iter().zip(JOINTS).all(|(d, (id, n))| d.id == id && d.name == n), "{d:?}");
        assert!(speed > 0.0);
    }

    #[test]
    fn goals_are_walked_at_the_speed_limit_and_kept_in_range() {
        let mut w = worker_at([2000; 6], true);
        assert!(w.goals(&[(1, 2100)]).unwrap_err().contains("Torque"));
        w.torque(true).unwrap();
        assert!(w.goals(&[(1, 2100), (2, 2990)]).unwrap_err().contains("shoulder_lift"));
        assert_eq!(w.motion.as_ref().unwrap().target, [2000; 6], "one bad value refuses all");
        w.goals(&[(1, 2100)]).unwrap();
        let mut seen = vec![];
        for _ in 0..5 {
            assert_eq!(step(&mut w), None);
            seen.push(w.servos.bus().position(1).unwrap());
        }
        assert_eq!(seen, [2036, 2072, 2100, 2100, 2100]);
        w.latched.store(true, Ordering::SeqCst);
        assert!(w.goals(&[(1, 2000)]).is_err() && w.torque(true).is_err());
    }

    #[test]
    fn a_blocked_joint_stops_the_arm_where_it_is() {
        let mut w = worker_at([2000; 6], true);
        w.torque(true).unwrap();
        w.goals(&[(3, 2900)]).unwrap();
        // Something holds the elbow at 2000 whatever it is told.
        let why = (0..60).find_map(|_| {
            w.servos.bus().set_position(3, 2000);
            step(&mut w)
        });
        assert!(why.unwrap().contains("elbow_flex"));
        assert_eq!(w.motion.as_ref().unwrap().goal, [2000; 6]);
    }

    /// Shoulder and elbow held up, weight pulling them to 1700 and 2300.
    fn raised() -> Worker<FakeBus> {
        let mut w = worker_at([2000; 6], true);
        w.torque(true).unwrap();
        w.servos.bus().weight = vec![(2, 1700), (3, 2300), (6, 1500)];
        w
    }

    #[test]
    fn a_stopped_arm_comes_down_slowly_and_lets_go() {
        let mut w = raised();
        w.goals(&[(1, 2500)]).unwrap();
        step(&mut w);
        assert!(w.lower().unwrap().contains("coming down"));
        assert!(w.goals(&[(1, 2100)]).unwrap_err().contains("coming down"));
        let (mut last, mut n) = (w.servos.positions(&IDS).unwrap(), 0);
        while w.lowering.is_some() {
            assert_eq!(step(&mut w), None);
            let now: Vec<u16> = IDS.iter().map(|i| w.servos.bus().position(*i).unwrap()).collect();
            // 6 ticks a reading is 0.46 rad/s.
            assert!(now.iter().zip(&last).all(|(a, b)| (*a as i32 - b.unwrap() as i32).abs() <= 8), "{last:?} {now:?}");
            assert!(w.lowering.is_none() || now[5] >= 1992, "the gripper keeps hold: {now:?}");
            (last, n) = (now.into_iter().map(Some).collect(), n + 1);
        }
        // Down where the weight rests, the unloaded joints where they stopped, and only then torque off.
        assert_eq!((last[1], last[2]), (Some(1700), Some(2300)));
        assert_eq!((last[0], last[3]), (Some(2036), Some(2000)));
        assert!((90..150).contains(&n), "{n} readings");
        assert!(IDS.iter().all(|i| !w.servos.bus().torque_on(*i)) && !w.state.lock().unwrap().torque);
    }

    #[test]
    fn a_second_stop_cuts_the_power() {
        let mut w = raised();
        w.lower().unwrap();
        // The same press twice is one press.
        w.lower().unwrap();
        assert!(w.servos.bus().torque_on(2));
        w.lowering.as_mut().unwrap().since -= SAME_PRESS;
        assert!(w.lower().unwrap().contains("power cut"));
        assert!(!w.servos.bus().torque_on(2) && w.lowering.is_none());
        // Stopping an arm that is already off is fine.
        assert_eq!(w.lower().unwrap(), "torque off");
    }

    #[test]
    fn an_arm_that_goes_silent_or_never_settles_still_lets_go() {
        let mut w = raised();
        w.lower().unwrap();
        for _ in 0..=BLOCKED_TICKS {
            w.advance(&vec![None; 6]);
        }
        assert!(!w.servos.bus().torque_on(2));
        // Never still: someone keeps moving it.
        let mut w = raised();
        w.lower().unwrap();
        let mut n = 0;
        while w.lowering.is_some() {
            w.advance(&vec![Some(2000 + 40 * (n % 2)); 6]);
            n += 1;
        }
        assert_eq!(n as f64, LOWER_MAX_S * READ_HZ + 1.0);
        // Torque off that does not get through is tried again.
        let mut w = raised();
        w.lower().unwrap();
        w.lowering.as_mut().unwrap().readings = 10_000;
        w.servos.bus().mute = vec![4];
        assert!(step(&mut w).unwrap().contains("servo 4") && w.lowering.is_some());
        w.servos.bus().mute.clear();
        assert_eq!(step(&mut w), None);
        assert!(w.lowering.is_none() && !w.state.lock().unwrap().torque);
    }

    /// Half way through its travel, moving as physics has it.
    fn physical() -> Worker<FakeBus> {
        let mut w = worker_at([2048; 6], true);
        w.cal.iter_mut().flatten().for_each(|c| c.zero = 2048);
        w.servos.bus().physics = Some(sim_physics());
        w.torque(true).unwrap();
        w
    }

    /// The simpler weights above fall at the same rate all the way; these get lighter as the arm folds.
    #[test]
    fn a_heavy_arm_is_nearly_down_when_it_lets_go() {
        for pose in [[2048u16; 6], [1800, 1900, 2000, 2100, 2200, 2300], [2048, 1500, 2600, 2048, 2048, 2048]] {
            let mut w = physical();
            w.torque(false).unwrap();
            IDS.iter().zip(pose).for_each(|(i, p)| w.servos.bus().set_position(*i, p));
            w.torque(true).unwrap();
            (0..50).for_each(|_| { step(&mut w); });
            w.lower().unwrap();
            let at = |w: &mut Worker<FakeBus>| IDS.map(|i| w.servos.bus().position(i).unwrap() as i32);
            let (mut was, mut n) = (at(&mut w), 0);
            while w.lowering.is_some() {
                step(&mut w);
                let now = at(&mut w);
                assert!(was.iter().zip(now).all(|(a, b)| (a - b).abs() <= 9), "no faster than about 0.5 rad/s: {was:?} {now:?}");
                (was, n) = (now, n + 1);
            }
            (0..200).for_each(|_| { w.servos.positions(&IDS).unwrap(); });
            let fell: Vec<i32> = was.iter().zip(at(&mut w)).map(|(a, b)| (a - b).abs()).collect();
            println!("{pose:?}: {:.1} s down, then fell {fell:?} ticks", n as f64 / READ_HZ);
            assert!(fell[1] < 60, "5 degrees at the shoulder: {fell:?}");
        }
    }

    #[test]
    fn measuring_finds_how_each_joint_really_moves() {
        let mut w = physical();
        let (tx, rx) = mpsc::channel();
        w.measure(vec![4, 1], tx.clone());
        w.measure(vec![0], tx);
        assert!(rx.recv().unwrap().unwrap_err().contains("being measured"));
        assert!(w.goals(&[(1, 2100)]).unwrap_err().contains("being measured"));
        let mut far = 0;
        let r = (0..10_000).find_map(|_| {
            assert_eq!(step(&mut w), None);
            far = far.max((w.servos.bus().position(2).unwrap() as i32 - 2048).abs());
            rx.try_recv().ok()
        });
        let r = r.unwrap().unwrap();
        assert!((130..175).contains(&far), "12 degrees to either side: {far}");
        assert_eq!(r.iter().map(|r| r.joint).collect::<Vec<_>>(), [4, 1]);
        for r in &r {
            let f = servo::fit(&r.samples, 2.76).unwrap();
            assert!(f.problem.is_none() && f.error_deg < 0.5 * f.ideal_error_deg, "{f:?}");
        }
        // Back where it began, and free to move again.
        assert!(w.measuring().is_none());
        for _ in 0..50 {
            step(&mut w);
        }
        assert!((w.servos.bus().position(2).unwrap() as i32 - 2048).abs() < 25);
        w.goals(&[(1, 2100)]).unwrap();
    }

    #[test]
    fn a_measurement_ends_early_when_it_should() {
        let run = |f: &dyn Fn(&mut Worker<FakeBus>, i32)| {
            let mut w = physical();
            let (tx, rx) = mpsc::channel();
            w.measure(vec![2], tx);
            (0..3000).find_map(|i| {
                f(&mut w, i);
                step(&mut w);
                rx.try_recv().ok()
            }).expect("it ended")
        };
        // Stopped by the person: it comes down as at any other time.
        assert!(run(&|w, i| if i == 200 { w.lower().unwrap(); }).unwrap_err().contains("Stopped"));
        // Something in the way.
        assert!(run(&|w, i| if i > 100 { w.servos.bus().physics = None; w.servos.bus().set_position(3, 2200); }).unwrap_err().contains("elbow_flex is blocked"));
        // The laptop slept: goals must not jump to where the sweep would be by now.
        assert!(run(&|w, i| if i == 300 { w.now += 5.0; }).unwrap_err().contains("paused"));
        // A few lost readings are fine, more are not.
        assert!(run(&|w, i| w.servos.bus().mute = if i % 40 < 3 { vec![5] } else { vec![] }).is_ok());
        assert!(run(&|w, i| if i == 200 { w.servos.bus().mute = vec![5]; }).unwrap_err().contains("stopped answering"));
        // No room to swing.
        let mut w = worker_at([2000, 2000, 1050, 2000, 2000, 2000], true);
        w.torque(true).unwrap();
        let (tx, rx) = mpsc::channel();
        w.measure(vec![0, 2], tx);
        assert!(rx.recv().unwrap().unwrap_err().contains("elbow_flex is too close"));
    }

    #[test]
    fn a_silent_servo_freezes_the_goals() {
        let mut w = worker_at([2000; 6], true);
        w.torque(true).unwrap();
        w.goals(&[(1, 2500)]).unwrap();
        step(&mut w);
        let mut r = vec![Some(2036); 6];
        r[4] = None;
        w.advance(&r);
        let m = w.motion.as_ref().unwrap();
        assert_eq!((m.goal[0], m.target[0]), (2036, 2036));
    }

    #[test]
    fn a_test_move_goes_out_and_back_and_reports() {
        let mut w = worker_at([2000; 6], true);
        w.torque(true).unwrap();
        let (tx, rx) = mpsc::channel();
        w.nudge(3, 45.0, tx.clone());
        assert!(rx.recv().unwrap().unwrap_err().contains("1 to 10"));
        w.nudge(3, 5.0, tx);
        assert!(w.goals(&[(1, 2100)]).unwrap_err().contains("test move"));
        let r = (0..200).find_map(|_| {
            step(&mut w);
            rx.try_recv().ok()
        });
        let r = r.unwrap().unwrap();
        assert!((r["moved_deg"].as_f64().unwrap() - 5.0).abs() < 0.1 && r["came_back_within_deg"] == 0.0, "{r}");
        assert_eq!(w.servos.bus().position(4), Some(2000));
    }

    #[test]
    fn calibration_needs_torque_off_and_is_kept_with_the_arm() {
        let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let (arms, _dir) = sim_arms(1);
        arms.torque("sim-1", true).unwrap();
        assert!(arms.calibrate("sim-1", "start").unwrap_err().contains("torque off"));
        arms.torque("sim-1", false).unwrap();
        arms.calibrate("sim-1", "start").unwrap();
        assert!(arms.torque("sim-1", true).unwrap_err().contains("calibration"));
        std::thread::sleep(Duration::from_millis(60));
        let no = arms.calibrate("sim-1", "finish").unwrap_err();
        assert!(no.contains("gripper: only 0%"), "{no}");
        arms.calibrate("sim-1", "cancel").unwrap();
        arms.shutdown();
        // An arm moved through its whole travel is calibrated, moves, and still is after the app restarts.
        std::env::set_var("GEAS_SIM_ARMS_MOVE", "1");
        let (arms, dir) = sim_arms(1);
        arms.calibrate("sim-1", "start").unwrap();
        std::thread::sleep(Duration::from_millis(4500));
        arms.calibrate("sim-1", "finish").unwrap();
        arms.torque("sim-1", true).unwrap();
        arms.goals("sim-1", vec![(1, 2048)]).unwrap();
        std::thread::sleep(Duration::from_millis(2000));
        let a = &arms.list()[0];
        assert!(a.calibrated && a.angles.as_ref().unwrap()[0].unwrap().abs() < 3.0, "{:?}", a.angles);
        arms.shutdown();
        std::env::set_var("GEAS_SIM_ARMS", "1");
        let again = Arms::new(dir.clone());
        assert!(again.list()[0].calibrated);
        std::env::remove_var("GEAS_SIM_ARMS");
        std::env::remove_var("GEAS_SIM_ARMS_MOVE");
        again.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
