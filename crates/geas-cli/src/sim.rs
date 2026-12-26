// SPDX-License-Identifier: Apache-2.0
//! Simulated robots for `geas mcp`, each running in real time on its own thread. This file opens no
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

impl SimRobot {
    pub fn start(robot: Robot, body: Body) -> Arc<Self> {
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
            let period = Duration::from_secs_f64(1.0 / HZ);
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
        for (n, k) in ["neck_pitch", "head_pitch", "head_yaw", "head_roll"].iter().enumerate() {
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
