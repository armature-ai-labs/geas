// SPDX-License-Identifier: Apache-2.0
//! Simulated robots for `geas mcp` and `geas operate`, each running in real time on its own thread. This file opens no
//! serial port and no network connection: it cannot reach a real robot.
//!
//! The thread owns the timing. A walk ends when its time is up whether or not whoever asked for it is
//! still there, and a stop latches until the simulation is reset.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use geas_core::duck::Duck;
use geas_robot::Robot;
use serde_json::{json, Value};

const HZ: f64 = 50.0;
const HEAD: [&str; 4] = ["neck_pitch", "head_pitch", "head_yaw", "head_roll"];
/// Time a duck gets to come to rest after a walk before its position is reported.
const SETTLE: u64 = 40;
/// Longest single move, in seconds: an agent has to look at the result and decide again.
pub const MAX_SECONDS: f64 = 10.0;

pub enum Body {
    Duck(Box<Duck>),
    /// Joints that follow their targets at a limited speed. No gravity, contact or load.
    Joints { at: Vec<f64> },
}

struct Inner {
    body: Body,
    tick: u64,
    stopped: bool,
    /// A move is running; only one at a time.
    busy: bool,
    // Duck: walking speeds until tick `walk_until`, then zero. Head pose and beak hold.
    twist: [f64; 3],
    head: [f64; 4],
    beak: f64,
    walk_until: u64,
    // Joints: a straight line from `from` at tick `begin` to `to` at tick `finish`.
    from: Vec<f64>,
    to: Vec<f64>,
    begin: u64,
    finish: u64,
}

pub struct SimRobot {
    pub robot: Robot,
    inner: Mutex<Inner>,
    ticked: Condvar,
}

/// How a move ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum End {
    Done,
    Cancelled,
    Stopped,
    Fell,
}

/// Where a duck is, from where it was when a walk began.
#[derive(Clone, Copy, Debug, Default)]
pub struct Way {
    /// Metres, in the heading it had then.
    pub forward: f64,
    pub left: f64,
    /// Radians turned to the left since. Full turns add up.
    pub turned: f64,
    pub seconds: f64,
}

impl SimRobot {
    pub fn start(robot: Robot, body: Body) -> Arc<Self> {
        Self::start_at(robot, body, 1.0)
    }

    /// `pace`: how many times faster than real time it runs, if the computer keeps up. For tests.
    pub fn start_at(robot: Robot, body: Body, pace: f64) -> Arc<Self> {
        let at = match &body {
            Body::Joints { at } => at.clone(),
            Body::Duck(_) => Vec::new(),
        };
        let s = Arc::new(Self {
            robot,
            inner: Mutex::new(Inner {
                body,
                tick: 0,
                stopped: false,
                busy: false,
                twist: [0.0; 3],
                head: [0.0; 4],
                beak: 0.0,
                walk_until: 0,
                from: at.clone(),
                to: at,
                begin: 0,
                finish: 0,
            }),
            ticked: Condvar::new(),
        });
        let weak = Arc::downgrade(&s);
        thread::spawn(move || {
            let period = Duration::from_secs_f64(1.0 / HZ / pace);
            let mut next = Instant::now();
            while let Some(s) = weak.upgrade() {
                s.advance();
                drop(s);
                next += period;
                match next.checked_duration_since(Instant::now()) {
                    Some(d) => thread::sleep(d),
                    // Fell behind (the computer slept, say): carry on from now, do not catch up.
                    None => next = Instant::now(),
                }
            }
        });
        s
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // A panic in one call must not take the stop away from the others.
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn advance(&self) {
        let mut g = self.lock();
        let i = &mut *g;
        i.tick += 1;
        if !i.stopped {
            if i.tick > i.walk_until {
                i.twist = [0.0; 3];
            }
            match &mut i.body {
                Body::Duck(d) => {
                    d.command(i.twist, i.head);
                    d.tick();
                }
                Body::Joints { at } => {
                    let k = if i.tick >= i.finish { 1.0 } else { (i.tick - i.begin) as f64 / (i.finish - i.begin) as f64 };
                    let want: Vec<f64> = i.from.iter().zip(&i.to).map(|(a, b)| a + (b - a) * k).collect();
                    self.robot.step_goal(at, &want, 1.0 / HZ);
                }
            }
        }
        drop(g);
        self.ticked.notify_all();
    }

    /// Refuse a move the robot cannot start now.
    fn ready(&self, i: &Inner) -> Result<(), String> {
        if i.stopped {
            return Err("stopped. Only the person can decide to start again; if they ask for it, reset_simulation clears the stop".into());
        }
        if matches!(&i.body, Body::Duck(d) if d.fallen()) {
            return Err("the duck has fallen. Tell the person; if they ask for it, reset_simulation stands it up at the start".into());
        }
        if i.busy {
            return Err("another move is still running. Wait for it, or stop".into());
        }
        Ok(())
    }

    /// Wait until `until`, or until something ends the move early.
    fn wait<'a>(&'a self, mut i: MutexGuard<'a, Inner>, until: u64, cancel: &AtomicBool) -> (MutexGuard<'a, Inner>, End) {
        loop {
            let end = if i.stopped {
                End::Stopped
            } else if matches!(&i.body, Body::Duck(d) if d.fallen()) {
                End::Fell
            } else if cancel.load(Ordering::SeqCst) {
                End::Cancelled
            } else if i.tick >= until {
                End::Done
            } else {
                i = self.ticked.wait(i).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            return (i, end);
        }
    }

    /// Send `[[command]]` values. Speeds run for `seconds` and then go to zero; a head pose or beak
    /// opening holds. Speeds that are not named are zero; poses that are not named stay as they are.
    pub fn command(&self, values: &BTreeMap<String, f64>, seconds: f64, cancel: &AtomicBool) -> Result<(End, String), String> {
        self.robot.check_commands(values).map_err(|no| no.join("\n"))?;
        check_seconds(seconds)?;
        let mut i = self.lock();
        self.ready(&i)?;
        let Body::Duck(d) = &i.body else { return Err(format!("the simulated {} takes joint targets, not commands", self.robot.id)) };
        let before = d.state().clone();
        let get = |k: &str| values.get(k).copied();
        i.twist = ["forward", "sideways", "turn"].map(|k| get(k).unwrap_or(0.0));
        for (n, k) in HEAD.iter().enumerate() {
            i.head[n] = get(k).unwrap_or(i.head[n]);
        }
        i.beak = get("beak").unwrap_or(i.beak);
        i.walk_until = i.tick + (seconds * HZ).round() as u64;
        i.busy = true;
        let until = i.walk_until;
        let (mut i, end) = self.wait(i, until, cancel);
        i.twist = [0.0; 3];
        i.walk_until = 0;
        // Let it come to rest, so the reported position is where it stays.
        let settled = i.tick + SETTLE;
        let (mut i, after) = self.wait(i, if matches!(end, End::Done | End::Cancelled) { settled } else { 0 }, &AtomicBool::new(false));
        i.busy = false;
        let Body::Duck(d) = &i.body else { unreachable!() };
        let s = d.state();
        let (sin, cos) = before.yaw.sin_cos();
        let (dx, dy) = (s.x - before.x, s.y - before.y);
        let turned = { let t = s.yaw - before.yaw; t.sin().atan2(t.cos()) };
        // Plain directions: "0.11 m right", not "-0.11 m left".
        let way = |v: f64, plus: &str, minus: &str| format!("{:.2} m {}", v.abs(), if v < 0.0 { minus } else { plus });
        let moved = format!(
            "It moved {} and {}, and turned {:.0} degrees {}.",
            way(cos * dx + sin * dy, "forward", "back"),
            way(cos * dy - sin * dx, "left", "right"),
            turned.to_degrees().abs(),
            if turned < 0.0 { "right" } else { "left" },
        );
        Ok((if after == End::Done { end } else { after }, moved))
    }

    /// Walk to a plan: on every step `plan` sees how far the duck has come and gives the next speeds (forward,
    /// left, turn), or None once it is there. Ends after `limit` seconds whatever the plan says. Returns whether
    /// the plan was done, and where the duck came to rest.
    pub fn drive(&self, limit: f64, cancel: &AtomicBool, mut plan: impl FnMut(&Way) -> Option<[f64; 3]>) -> Result<(End, bool, Way), String> {
        let mut i = self.lock();
        self.ready(&i)?;
        let Body::Duck(d) = &i.body else { return Err(format!("the simulated {} does not walk", self.robot.id)) };
        let from = d.state().clone();
        let (begin, mut last) = (i.tick, from.yaw);
        let mut way = Way::default();
        let mut look = |i: &Inner, way: &mut Way| {
            let Body::Duck(d) = &i.body else { unreachable!() };
            let s = d.state();
            let (sin, cos) = from.yaw.sin_cos();
            let (dx, dy, dyaw) = (s.x - from.x, s.y - from.y, s.yaw - last);
            last = s.yaw;
            *way = Way {
                forward: cos * dx + sin * dy,
                left: cos * dy - sin * dx,
                turned: way.turned + dyaw.sin().atan2(dyaw.cos()),
                seconds: (i.tick - begin) as f64 / HZ,
            };
        };
        i.busy = true;
        let mut there = false;
        let (end, refused) = loop {
            look(&i, &mut way);
            if way.seconds >= limit {
                break (End::Done, None);
            }
            let Some(twist) = plan(&way) else {
                there = true;
                break (End::Done, None);
            };
            let named = ["forward", "sideways", "turn"].iter().zip(twist).map(|(k, v)| (k.to_string(), v)).collect();
            if let Err(no) = self.robot.check_commands(&named) {
                break (End::Done, Some(no.join("\n")));
            }
            i.twist = twist;
            // If whoever steers falls behind, the duck stops by itself a tenth of a second later.
            i.walk_until = i.tick + 5;
            let next = i.tick + 1;
            let (now, end) = self.wait(i, next, cancel);
            i = now;
            if end != End::Done {
                break (end, None);
            }
        };
        i.twist = [0.0; 3];
        i.walk_until = 0;
        let settled = if matches!(end, End::Done | End::Cancelled) { i.tick + SETTLE } else { 0 };
        let (mut i, after) = self.wait(i, settled, &AtomicBool::new(false));
        look(&i, &mut way);
        i.busy = false;
        match refused {
            Some(no) => Err(no),
            None => Ok((if after == End::Done { end } else { after }, there, way)),
        }
    }

    /// Where each body of the duck is, for drawing it ([`Duck::poses`]).
    pub fn poses(&self) -> Option<Vec<f64>> {
        match &self.lock().body {
            Body::Duck(d) => Some(d.poses().to_vec()),
            Body::Joints { .. } => None,
        }
    }

    /// How far the head is from where it rests (rad): neck pitch, head pitch, head yaw, head roll.
    pub fn head(&self) -> Option<[f64; 4]> {
        match &self.lock().body {
            Body::Duck(d) => Some(HEAD.map(|n| self.robot.joints.iter().position(|j| j.name == n).map_or(0.0, |k| d.state().joints[k] - d.home()[k]))),
            Body::Joints { .. } => None,
        }
    }

    /// Move the head to a pose from where it rests, as [`SimRobot::head`] gives it, and return after `seconds`. It holds.
    pub fn pose_head(&self, pose: [f64; 4], seconds: f64, cancel: &AtomicBool) -> Result<End, String> {
        self.robot.check_commands(&HEAD.iter().zip(pose).map(|(k, v)| (k.to_string(), v)).collect()).map_err(|no| no.join("
"))?;
        check_seconds(seconds)?;
        let mut i = self.lock();
        self.ready(&i)?;
        i.head = pose;
        i.busy = true;
        let until = i.tick + (seconds * HZ).round() as u64;
        let (mut i, end) = self.wait(i, until, cancel);
        i.busy = false;
        Ok(end)
    }

    /// Move joints to `targets` (rad) in a straight line, over `seconds` or as fast as the speed limit
    /// allows, whichever is longer. Joints that are not named stay where they are.
    pub fn move_joints(&self, targets: &BTreeMap<String, f64>, seconds: f64, cancel: &AtomicBool) -> Result<(End, String), String> {
        self.robot.check_joints(targets).map_err(|no| no.join("\n"))?;
        check_seconds(seconds)?;
        let mut i = self.lock();
        self.ready(&i)?;
        let Body::Joints { at } = &i.body else { return Err("this simulation has no joint control".into()) };
        let from = at.clone();
        let to: Vec<f64> = self.robot.joints.iter().zip(&from).map(|(j, now)| targets.get(&j.name).copied().unwrap_or(*now)).collect();
        let far = from.iter().zip(&to).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let fastest = self.robot.safety.max_joint_speed.map_or(0.0, |v| far / v);
        (i.from, i.to) = (from, to);
        i.begin = i.tick;
        i.finish = i.tick + (seconds.max(fastest) * HZ).ceil().max(1.0) as u64;
        i.busy = true;
        // One tick more, for the last fraction of a step the speed limit may leave.
        let until = i.finish + 1;
        let (mut i, end) = self.wait(i, until, cancel);
        i.busy = false;
        let Body::Joints { at } = &i.body else { unreachable!() };
        // Hold where it is, whatever ended the move.
        let at = at.clone();
        i.from.clone_from(&at);
        i.to.clone_from(&at);
        let now: Vec<String> = self.robot.joints.iter().zip(&at).filter(|(j, _)| targets.contains_key(&j.name)).map(|(j, v)| format!("{} {v:.3}", j.name)).collect();
        Ok((end, format!("Now at (rad): {}.", now.join(", "))))
    }

    /// Stop now, and refuse every move until `reset`.
    pub fn stop(&self) {
        let mut i = self.lock();
        i.stopped = true;
        i.twist = [0.0; 3];
        i.walk_until = 0;
        drop(i);
        self.ticked.notify_all();
    }

    /// Put the simulated robot back at its start and clear a stop or a fall. Not for real robots.
    pub fn reset(&self) -> Result<(), String> {
        let mut i = self.lock();
        if i.busy {
            return Err("a move is still running. Stop it first".into());
        }
        (i.stopped, i.twist, i.head, i.beak, i.walk_until) = (false, [0.0; 3], [0.0; 4], 0.0, 0);
        let home: Vec<f64> = self.robot.joints.iter().map(|j| j.home).collect();
        match &mut i.body {
            Body::Duck(d) => d.reset(),
            Body::Joints { at } => at.clone_from(&home),
        }
        (i.from, i.to) = (home.clone(), home);
        Ok(())
    }

    pub fn status(&self) -> &'static str {
        let i = self.lock();
        match &i.body {
            _ if i.stopped => "stopped",
            Body::Duck(d) if d.fallen() => "fallen",
            _ if i.busy => "moving",
            _ => "ready",
        }
    }

    pub fn state(&self) -> Value {
        let status = self.status();
        let i = self.lock();
        let r = |x: f64| (x * 1000.0).round() / 1000.0;
        let joints = |v: &[f64]| self.robot.joints.iter().zip(v).map(|(j, x)| (j.name.clone(), json!(r(*x)))).collect::<serde_json::Map<_, _>>();
        match &i.body {
            Body::Duck(d) => {
                let s = d.state();
                json!({
                    "robot": self.robot.id, "simulated": true, "status": status,
                    "position_from_start_m": { "forward": r(s.x), "left": r(s.y) },
                    "heading_from_start_rad": r(s.yaw),
                    "speed_m_s": { "forward": r(s.speed[0]), "left": r(s.speed[1]) },
                    "tilt_rad": r(s.tilt),
                    "beak": r(i.beak),
                    "joints_rad": joints(&s.joints),
                })
            }
            Body::Joints { at } => json!({
                "robot": self.robot.id, "simulated": true, "status": status, "joints_rad": joints(at),
            }),
        }
    }
}

fn check_seconds(s: f64) -> Result<(), String> {
    if (0.1..=MAX_SECONDS).contains(&s) {
        Ok(())
    } else {
        Err(format!("seconds = {s} is outside 0.1 to {MAX_SECONDS}. For a longer move, look at the result and send another"))
    }
}
