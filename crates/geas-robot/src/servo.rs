// SPDX-License-Identifier: Apache-2.0
//! How a real servo joint differs from an ideal one, and fitting that to a robot from slow sweeps.
//!
//! An ideal simulated joint goes where it is told. A real one sticks in gear friction until its goal is far
//! enough ahead, then moves at a speed set by the servo's own control loop, stops a little short, and is read
//! back late. A policy trained against the ideal joint meets all of that for the first time on the robot.
//!
//! [`ServoModel`] is one joint with those effects. [`fit`] finds its numbers from recorded sweeps and scores them
//! on a sweep speed the fit did not see. The model, the sweep speeds and the moment arms follow
//! so101-hybrid-manipulation (Apache-2.0, see NOTICE), which measured them on a real SO-101.
//!
//! Gear play cannot be told apart from sticking with the servo's own encoder: both show up as a goal that moves
//! while the joint does not. [`ServoParams::stick`] holds the two together.

use std::collections::VecDeque;
use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

/// Encoder ticks per radian.
const TPR: f64 = 4096.0 / TAU;
const TICK_DEG: f64 = 360.0 / 4096.0;
/// Integration step, seconds.
const H: f64 = 0.001;

/// One joint of a real arm. Distances are encoder ticks (0.088 degrees), moment arms centimetres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ServoParams {
    /// Speed per unit of error while moving, 1/s.
    pub gain: f64,
    /// Fastest speed, rad/s. Not measured: slow sweeps never reach it.
    pub max_speed: f64,
    /// How far the goal must get ahead before the joint moves, with no load on it.
    pub stick: f64,
    /// Added to `stick` per cm of moment arm when moving against gravity, taken off when moving with it.
    pub stick_per_cm: f64,
    /// The joint stops again once the error is below this share of what it took to start.
    pub stop_share: f64,
    /// How far its load pulls a joint past its goal, per cm of moment arm.
    pub sag_per_cm: f64,
    /// From sending a goal to seeing its effect in a reading, seconds.
    pub delay: f64,
}

impl ServoParams {
    /// The goal lead that starts the joint moving in direction `dir` (+1 or -1).
    pub fn breakaway(&self, arm_cm: f64, dir: f64) -> f64 {
        (self.stick - self.stick_per_cm * arm_cm * dir).max(1.0)
    }
}

/// A simulated joint that moves like the measured one.
#[derive(Clone, Debug)]
pub struct ServoModel {
    p: ServoParams,
    x: f64,
    moving: bool,
    /// Positions not yet visible in a reading, one per millisecond.
    late: VecDeque<f64>,
}

impl ServoModel {
    pub fn new(p: ServoParams, ticks: f64) -> Self {
        Self { p, x: ticks, moving: false, late: vec![ticks; (p.delay.max(0.0) / H).round() as usize].into() }
    }

    /// Move for `dt` seconds towards `goal` ticks, with the load `arm_cm` out from the joint.
    pub fn step(&mut self, goal: f64, arm_cm: f64, dt: f64) {
        let p = &self.p;
        let goal = goal + p.sag_per_cm * arm_cm;
        for _ in 0..(dt / H).round() as usize {
            let e = goal - self.x;
            let start = p.breakaway(arm_cm, e.signum());
            if !self.moving && e.abs() >= start {
                self.moving = true;
            }
            if self.moving {
                if e.abs() < (p.stop_share * start).max(0.5) {
                    self.moving = false;
                } else {
                    let v = (p.gain * e).clamp(-p.max_speed * TPR, p.max_speed * TPR);
                    self.x += (v * H).clamp(-e.abs(), e.abs());
                }
            }
            if !self.late.is_empty() {
                self.late.pop_front();
                self.late.push_back(self.x);
            }
        }
    }

    /// What the encoder reads now: a whole tick, `delay` late.
    pub fn read(&self) -> f64 {
        self.late.front().copied().unwrap_or(self.x).round()
    }
}

/// How far out the load hangs from an SO-101 joint, cm; positive when gravity pulls towards larger angles.
/// `q`: joint angles in rad, base to gripper, zero as in the robot profile. Zero for joints that carry no weight.
pub fn so101_moment_arm(joint: usize, q: &[f64]) -> f64 {
    let (lift, elbow, wrist) = (q[1], q[2], q[3]);
    match joint {
        1 => 9.85 * (lift - 1.3269).cos() + 7.64 * (lift + elbow - 0.0535).cos() + 2.44 * (lift + elbow + wrist).cos(),
        2 => 11.12 * (lift + elbow - 0.0526).cos() + 3.67 * (lift + elbow + wrist).cos(),
        _ => 0.0,
    }
}

/// Sweep speeds, rad/s, and how often each goes there and back. The fit uses the first and the last; the one in
/// between checks it. Joints of this kind stall below 0.085 rad/s, so the first shows the sticking.
pub const SWEEPS: [(f64, u32); 3] = [(0.05, 1), (0.1, 1), (0.3, 2)];
const CHECK: usize = 1;
/// Standing still before each sweep, seconds.
const REST: f64 = 0.5;

/// Seconds a joint's sweeps take at `amplitude` rad.
pub fn sweep_seconds(amplitude: f64) -> f64 {
    SWEEPS.iter().map(|(v, n)| REST + 4.0 * amplitude / v * *n as f64).sum()
}

/// Which sweep is running `t` seconds in, and the joint's offset from its starting angle, rad. `None` at the end.
pub fn sweep_at(t: f64, amplitude: f64) -> Option<(usize, f64)> {
    let mut left = t;
    for (k, (v, n)) in SWEEPS.iter().enumerate() {
        let long = 4.0 * amplitude / v * *n as f64;
        if left < REST + long {
            // Up, down past the start, and up again to it.
            let s = ((left - REST).max(0.0) * v / amplitude) % 4.0;
            return Some((k, amplitude * if s < 1.0 { s } else if s < 3.0 { 2.0 - s } else { s - 4.0 }));
        }
        left -= REST + long;
    }
    None
}

/// One reading during a sweep: when, what the joint read, and the goal sent right after.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Sample {
    pub sweep: usize,
    pub t: f64,
    pub ticks: f64,
    pub goal: f64,
    pub arm_cm: f64,
}

/// A joint's fitted numbers and how good they are.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Fit {
    pub params: ServoParams,
    /// Error on the sweep the fit did not see, degrees rms: this model, and a perfect joint.
    pub error_deg: f64,
    pub ideal_error_deg: f64,
    /// How far the goal gets ahead before the joint moves, in the pose it was measured in: towards smaller angles
    /// and towards larger ones, degrees.
    pub stick_deg: [f64; 2],
    /// Set when the numbers should not be used, and why.
    pub problem: Option<String>,
}

fn sweeps(s: &[Sample]) -> Vec<&[Sample]> {
    s.chunk_by(|a, b| a.sweep == b.sweep).collect()
}

/// Mean squared error, ticks, of the model over one sweep.
fn error(p: ServoParams, s: &[Sample]) -> f64 {
    let mut m = ServoModel::new(p, s[0].ticks);
    let mut sum = 0.0;
    for w in s.windows(2) {
        m.step(w[0].goal, w[0].arm_cm, w[1].t - w[0].t);
        sum += (m.read() - w[1].ticks).powi(2);
    }
    sum / (s.len() - 1) as f64
}

/// Fit [`ServoParams`] to the readings of one joint's sweeps ([`SWEEPS`], in order).
pub fn fit(samples: &[Sample], max_speed: f64) -> Result<Fit, String> {
    let all = sweeps(samples);
    if all.len() != SWEEPS.len() || all.iter().any(|s| s.len() < 50) {
        return Err("the recording does not hold every sweep".into());
    }
    let loaded = samples.iter().any(|s| s.arm_cm.abs() > 0.5);
    let params = |v: &[f64], delay: f64| ServoParams {
        gain: v[0].abs().clamp(1.0, 200.0),
        max_speed,
        stick: v[1].abs(),
        stop_share: v[2].abs().min(0.95),
        stick_per_cm: if loaded { v[3] } else { 0.0 },
        sag_per_cm: if loaded { v[4] } else { 0.0 },
        delay,
    };
    let train: Vec<&[Sample]> = all.iter().enumerate().filter(|(k, _)| *k != CHECK).map(|(_, s)| *s).collect();
    let cost = |v: &[f64], delay: f64| train.iter().map(|s| error(params(v, delay), s)).sum::<f64>();
    let n = if loaded { 5 } else { 3 };
    let mut best = (f64::INFINITY, vec![], 0.0);
    let search = |from: &[f64], delay: f64| nelder_mead(|v| cost(v, delay), from, &[6.0, 3.0, 0.25, 0.4, 0.4][..n]);
    for ms in (0..=80).step_by(10) {
        let delay = ms as f64 / 1000.0;
        for stick in [4.0, 9.0] {
            for stop in [0.3, 0.8] {
                let (c, v) = search(&[20.0, stick, stop, 0.3, 0.3][..n], delay);
                if c < best.0 {
                    best = (c, v, delay);
                }
            }
        }
    }
    for ms in [-6, -3, 3, 6, 0] {
        let delay = (best.2 + ms as f64 / 1000.0).max(0.0);
        let (c, v) = search(&best.1, delay);
        if c < best.0 {
            best = (c, v, delay);
        }
    }
    let p = params(&best.1, best.2);
    let check = all[CHECK];
    let ideal = check.windows(2).map(|w| (w[0].goal - w[1].ticks).powi(2)).sum::<f64>() / (check.len() - 1) as f64;
    let (error_deg, ideal_error_deg) = (error(p, check).sqrt() * TICK_DEG, ideal.sqrt() * TICK_DEG);
    let arm = samples.iter().map(|s| s.arm_cm).sum::<f64>() / samples.len() as f64;
    let span = |f: fn(&Sample) -> f64| {
        let (lo, hi) = samples.iter().map(f).fold((f64::MAX, f64::MIN), |(l, h), x| (l.min(x), h.max(x)));
        hi - lo
    };
    let problem = if span(|s| s.ticks) < 0.7 * span(|s| s.goal) {
        Some("the joint did not follow its goal: something held it, or it is too weak here".into())
    } else if error_deg > 0.6 * ideal_error_deg && error_deg > 0.12 {
        Some("the model does not match how this joint moves. Check for loose screws, then measure again".into())
    } else if loaded && p.sag_per_cm * arm.abs() < -3.0 {
        Some("its weight seems to pull it upwards: the joint's direction or its calibration is wrong".into())
    } else {
        None
    };
    Ok(Fit { params: p, error_deg, ideal_error_deg, stick_deg: [-1.0, 1.0].map(|d| p.breakaway(arm, d) * TICK_DEG), problem })
}

/// Minimise `f` from `x0`, first trying steps of `size` in each direction.
fn nelder_mead(f: impl Fn(&[f64]) -> f64, x0: &[f64], size: &[f64]) -> (f64, Vec<f64>) {
    let n = x0.len();
    let mut s: Vec<(f64, Vec<f64>)> = (0..=n).map(|i| {
        let mut x = x0.to_vec();
        if i > 0 {
            x[i - 1] += size[i - 1];
        }
        (f(&x), x)
    }).collect();
    for _ in 0..80 * n {
        s.sort_by(|a, b| a.0.total_cmp(&b.0));
        if s[n].0 - s[0].0 < 1e-4 * s[0].0.max(1e-3) {
            break;
        }
        let mid: Vec<f64> = (0..n).map(|k| s[..n].iter().map(|p| p.1[k]).sum::<f64>() / n as f64).collect();
        let at = |t: f64| {
            let x: Vec<f64> = mid.iter().zip(&s[n].1).map(|(m, w)| m + t * (w - m)).collect();
            (f(&x), x)
        };
        let r = at(-1.0);
        let new = if r.0 < s[0].0 {
            let e = at(-2.0);
            if e.0 < r.0 { e } else { r }
        } else if r.0 < s[n - 1].0 {
            r
        } else {
            let c = at(if r.0 < s[n].0 { -0.5 } else { 0.5 });
            if c.0 < s[n].0.min(r.0) {
                c
            } else {
                let low = s[0].1.clone();
                for p in &mut s[1..] {
                    p.1.iter_mut().zip(&low).for_each(|(x, l)| *x = l + 0.5 * (*x - l));
                    p.0 = f(&p.1);
                }
                continue;
            }
        };
        s[n] = new;
    }
    s.sort_by(|a, b| a.0.total_cmp(&b.0));
    s.swap_remove(0)
}

/// A servo joint simulated from its physics (motor, gears with friction, weight), for simulated arms and to test
/// [`fit`] against something that is not the model it fits. Numbers are of the size of an STS3215 at 12 V.
#[derive(Clone, Debug)]
pub struct PhysicalJoint {
    /// Friction with no load, and its growth with load; N m and N m per N m.
    pub friction: f64,
    pub friction_load: f64,
    /// Torque per rad of error, N m.
    pub stiffness: f64,
    /// Travel, ticks.
    pub ends: (f64, f64),
    /// Position (ticks) and speed (rad/s).
    pub x: f64,
    pub v: f64,
}

impl PhysicalJoint {
    pub fn new(ticks: f64, ends: (f64, f64)) -> Self {
        Self { friction: 0.09, friction_load: 0.25, stiffness: 15.0, ends, x: ticks, v: 0.0 }
    }

    /// `goal`: ticks, or `None` with torque off. `arm_cm`: as [`so101_moment_arm`].
    pub fn step(&mut self, goal: Option<f64>, arm_cm: f64, dt: f64) {
        const STALL: f64 = 2.9;
        const FREE_SPEED: f64 = 4.7;
        const INERTIA: f64 = 0.02;
        const NM_PER_CM: f64 = 0.027;
        for _ in 0..(dt / H).round() as usize {
            let load = NM_PER_CM * arm_cm;
            let motor = goal.map_or(0.0, |g| (self.stiffness * (g - self.x) / TPR).clamp(-STALL, STALL) - STALL / FREE_SPEED * self.v);
            let push = motor + load;
            let kinetic = self.friction + self.friction_load * load.abs();
            if self.v == 0.0 && push.abs() <= 1.5 * kinetic {
                continue;
            }
            let dir = if self.v == 0.0 { push.signum() } else { self.v.signum() };
            let v = self.v + (push - dir * kinetic) / INERTIA * H;
            self.v = if self.v != 0.0 && v * self.v < 0.0 { 0.0 } else { v };
            self.x += self.v * TPR * H;
            if self.x <= self.ends.0 || self.x >= self.ends.1 {
                (self.x, self.v) = (self.x.clamp(self.ends.0, self.ends.1), 0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: f64 = 0.21;

    /// Record the sweeps of something that takes a goal for 20 ms and gives a reading.
    fn record(start: f64, arm: f64, mut joint: impl FnMut(f64, f64) -> f64) -> Vec<Sample> {
        let (mut out, mut ticks) = (vec![], start);
        for i in 0.. {
            // Readings are never exactly on time.
            let t = i as f64 * 0.02 + 0.003 * ((i * 7 % 5) as f64 / 5.0);
            let Some((sweep, at)) = sweep_at(t, A) else { break };
            let goal = (start + at * TPR).round();
            out.push(Sample { sweep, t, ticks, goal, arm_cm: arm });
            ticks = joint(goal, 0.02);
        }
        out
    }

    #[test]
    fn sweeps_go_there_and_back() {
        let n = (sweep_seconds(A) * 1000.0) as usize;
        let at: Vec<(usize, f64)> = (0..n).map(|i| sweep_at(i as f64 / 1000.0, A).unwrap()).collect();
        assert!(sweep_at(sweep_seconds(A) + 0.001, A).is_none());
        assert!(at.windows(2).all(|w| (w[1].1 - w[0].1).abs() < 0.3 * 0.0011), "no jumps");
        for k in 0..3 {
            let of = |f: fn(f64, f64) -> f64| at.iter().filter(|a| a.0 == k).map(|a| a.1).fold(0.0, f);
            assert!((of(f64::max) - A).abs() < 1e-3 && (of(f64::min) + A).abs() < 1e-3);
        }
        assert!((30.0..35.0).contains(&sweep_seconds(A)), "{}", sweep_seconds(A));
    }

    #[test]
    fn finds_the_numbers_of_its_own_model() {
        // The shoulder lift of the SO-101 in so101-hybrid-manipulation.
        let p = ServoParams { gain: 13.0, max_speed: 3.0, stick: 6.0, stick_per_cm: 0.4, stop_share: 0.5, sag_per_cm: 0.5, delay: 0.02 };
        let mut m = ServoModel::new(p, 2000.0);
        let f = fit(&record(2000.0, 10.0, |g, dt| { m.step(g, 10.0, dt); m.read() }), 3.0).unwrap();
        println!("{f:?}");
        assert!(f.problem.is_none() && f.error_deg < 0.1, "{f:?}");
        assert!((f.stick_deg[0] - 10.0 * TICK_DEG).abs() < 0.15 && (f.stick_deg[1] - 2.0 * TICK_DEG).abs() < 0.15, "{f:?}");
        assert!((f.params.delay - 0.02).abs() < 0.012 && (f.params.gain - 13.0).abs() < 4.0, "{f:?}");
    }

    #[test]
    fn matches_a_joint_simulated_from_its_physics() {
        for (friction, arm) in [(0.09, 0.0), (0.05, 0.0), (0.09, 8.0), (0.07, 14.0), (0.09, -8.0)] {
            let mut j = PhysicalJoint::new(2000.0, (1000.0, 3000.0));
            j.friction = friction;
            let mut late = 2000.0;
            let r = record(2000.0, arm, |g, dt| {
                j.step(Some(g), arm, dt);
                // One reading late, and now and then a tick off.
                let noise = if (j.x * 13.7) as i64 % 9 == 0 { 1.0 } else { 0.0 };
                std::mem::replace(&mut late, j.x.round() + noise)
            });
            let f = fit(&r, 3.0).unwrap();
            println!("friction {friction} arm {arm}: {:.2} deg against {:.2} ideal, {:?}, {:?}", f.error_deg, f.ideal_error_deg, f.stick_deg, f.params);
            assert!(f.problem.is_none() && f.error_deg < 0.5 * f.ideal_error_deg, "{f:?}");
            if arm > 0.0 {
                assert!(f.stick_deg[0] > f.stick_deg[1], "lifting takes more than lowering: {f:?}");
            }
        }
    }

    #[test]
    fn says_when_the_numbers_are_no_good() {
        let held = fit(&record(2000.0, 0.0, |g, _| g.clamp(1970.0, 2030.0)), 3.0).unwrap();
        assert!(held.problem.unwrap().contains("did not follow"));
        // Shaken by something else: nothing about it follows the goal's rules.
        let mut i = 0;
        let loose = fit(&record(2000.0, 0.0, |g, _| { i += 1; (g + 12.0 * (i as f64 * 0.37).sin()).round() }), 3.0).unwrap();
        assert!(loose.problem.unwrap().contains("loose screws"));
        // A joint wired the other way round lifts when it should lower.
        let mut j = PhysicalJoint::new(2000.0, (1000.0, 3000.0));
        let turned = fit(&record(2000.0, 12.0, |g, dt| { j.step(Some(g), -12.0, dt); j.x.round() }), 3.0).unwrap();
        assert!(turned.problem.as_deref().unwrap_or("").contains("direction"), "{turned:?}");
        assert!(fit(&[], 3.0).is_err());
    }

    #[test]
    fn a_physical_joint_drops_without_torque_and_holds_with_it() {
        let mut j = PhysicalJoint::new(2000.0, (1000.0, 3000.0));
        j.step(Some(2000.0), 14.0, 2.0);
        assert!((1.0..25.0).contains(&(j.x - 2000.0)), "sags a little: {}", j.x);
        j.step(None, 14.0, 3.0);
        assert_eq!(j.x, 3000.0);
    }
}
