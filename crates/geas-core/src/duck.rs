// SPDX-License-Identifier: Apache-2.0
//! One simulated microDuck that walks where it is told: MuJoCo physics, the servo model and sensor
//! noise the policies trained with, and a trained walking policy driving the joints, its targets held
//! inside the real duck's limits. No random pushes and no random commands.

use std::path::Path;

use crate::bam::{BamCfg, M6Params};
use crate::env::{BatchEnv, Look};
use crate::policy::Policy;
use crate::task::{TaskCfg, TaskKind, HOME};

pub struct Duck {
    env: BatchEnv,
    policy: Policy,
    qpos: Vec<f64>,
    /// Joint positions it stands in, in the profile's order.
    home: Vec<f64>,
    /// Where it started: x, y, yaw. States are reported relative to this.
    start: [f64; 3],
    fallen: bool,
    state: DuckState,
    /// Where each body is, for drawing ([`BatchEnv::body_poses`]).
    poses: Vec<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DuckState {
    /// Metres forward and left of the starting point, in the starting heading.
    pub x: f64,
    pub y: f64,
    /// Heading from the start (rad, left positive).
    pub yaw: f64,
    /// Lean from upright (rad).
    pub tilt: f64,
    /// Forward and left speed (m/s).
    pub speed: [f64; 2],
    /// Joint positions in the profile's order.
    pub joints: Vec<f64>,
}

impl Duck {
    /// `robot_dir`: the replica's `mjlab_microduck/robot` folder. `servo`: "hd1910" or "xl330". `straight_legs`:
    /// the standing pose of the task the policy was trained with ([`TaskCfg::straight_legs`]).
    pub fn new(robot_dir: &Path, params: &Path, servo: &str, straight_legs: bool, policy: Policy) -> Result<Self, String> {
        let cfg = TaskCfg {
            episode_ticks: u32::MAX,
            push_vel: 0.0,
            real_limits: true,
            straight_legs,
            ..TaskCfg::for_kind(TaskKind::Velocity)
        };
        let home = HOME.iter().map(|h| cfg.home(h.0)).collect();
        let env = BatchEnv::new(
            &robot_dir.join("microduck/scene_walk.xml").to_string_lossy(),
            M6Params::from_json_file(&params.to_string_lossy())?,
            1,
            1,
            cfg,
            BamCfg::by_name(servo).ok_or_else(|| format!("unknown servo model {servo}"))?,
            0,
        )?;
        if (policy.inputs(), policy.outputs()) != (env.obs_dim, HOME.len()) {
            return Err(format!(
                "this policy takes {} inputs and gives {} outputs; a walking policy takes {} and gives {}",
                policy.inputs(), policy.outputs(), env.obs_dim, HOME.len()
            ));
        }
        let qpos = vec![0.0; env.nq()];
        let mut d = Self { env, policy, qpos, home, start: [0.0; 3], fallen: false, state: DuckState::default(), poses: Vec::new() };
        d.reset();
        Ok(d)
    }

    /// Stand at the starting point with zero speed and the head at home.
    pub fn reset(&mut self) {
        self.env.disable_body_dr(); // also resets the env
        self.env.set_command([0.0; 3], [0.0; 4]);
        self.start = [0.0; 3];
        self.fallen = false;
        self.read();
        self.start = [self.state.x, self.state.y, self.state.yaw];
        self.read();
    }

    /// Walking speeds (forward m/s, left m/s, turn left rad/s) and head pose from home (rad: neck
    /// pitch, head pitch, head yaw, head roll). Held until changed.
    pub fn command(&mut self, twist: [f64; 3], head: [f64; 4]) {
        self.env.set_command(twist, head);
    }

    /// One 20 ms control step. Does nothing once the duck has fallen.
    pub fn tick(&mut self) {
        if self.fallen {
            return;
        }
        let action = self.policy.act(&self.env.obs);
        self.env.step(&action);
        if self.env.done[0] != 0 {
            // The env has already stood the duck up again for training. Keep the state from just
            // before the fall and stay down.
            self.fallen = true;
            return;
        }
        self.read();
    }

    pub fn fallen(&self) -> bool {
        self.fallen
    }

    pub fn state(&self) -> &DuckState {
        &self.state
    }

    /// Its visual meshes, for drawing it.
    pub fn look(&self) -> Look {
        self.env.look()
    }

    /// Position and orientation of each body from the start, in the order [`Duck::look`] numbers them.
    pub fn poses(&self) -> &[f64] {
        &self.poses
    }

    /// Joint positions it stands in, in the profile's order.
    pub fn home(&self) -> &[f64] {
        &self.home
    }

    fn read(&mut self) {
        self.env.env_qpos(0, &mut self.qpos);
        let q = &self.qpos;
        let (w, x, y, z) = (q[3], q[4], q[5], q[6]);
        let yaw = (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z));
        let (s, c) = self.start[2].sin_cos();
        let (dx, dy) = (q[0] - self.start[0], q[1] - self.start[1]);
        let turn = yaw - self.start[2];
        let critic = &self.env.critic;
        self.state = DuckState {
            x: c * dx + s * dy,
            y: c * dy - s * dx,
            yaw: turn.sin().atan2(turn.cos()),
            tilt: (1.0 - 2.0 * (x * x + y * y)).clamp(-1.0, 1.0).acos(),
            speed: [critic[0] as f64, critic[1] as f64],
            joints: self.home.iter().enumerate().map(|(j, h)| critic[9 + j] as f64 + h).collect(),
        };
        // Drawn from the same start as the state is reported.
        self.env.body_poses(&mut self.poses);
        let (hs, hc) = (-self.start[2] / 2.0).sin_cos();
        for b in self.poses.chunks_exact_mut(7) {
            let (dx, dy, w, x, y, z) = (b[0] - self.start[0], b[1] - self.start[1], b[3], b[4], b[5], b[6]);
            (b[0], b[1]) = (c * dx + s * dy, c * dy - s * dx);
            (b[3], b[4], b[5], b[6]) = (hc * w - hs * z, hc * x - hs * y, hc * y + hs * x, hc * z + hs * w);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A policy that answers the same whatever it sees cannot balance.
    fn frozen_legs() -> Policy {
        Policy::constant(61, vec![0.8; 14])
    }

    fn robot() -> Option<std::path::PathBuf> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let robot = root.join("third_party/microduck-replica/software/training/src/mjlab_microduck/robot");
        if !robot.is_dir() {
            assert!(std::env::var_os("CI").is_none(), "CI must fetch the microDuck model");
            eprintln!("skipped: the microDuck model is not here (run scripts/setup.sh)");
            return None;
        }
        Some(robot)
    }

    /// The pose it starts in, what its joint readings count from and what an action of zero asks for are the same.
    #[test]
    fn it_stands_in_the_pose_its_policy_was_trained_with() {
        let Some(robot) = robot() else { return };
        for straight in [false, true] {
            let mut d = Duck::new(&robot, &robot.join("hd1910/1910_m6.json"), "hd1910", straight, Policy::constant(61, vec![0.0; 14])).unwrap();
            let off = |d: &Duck| HOME.iter().zip(&d.state().joints).map(|(h, q)| (q - if straight { 0.0 } else { h.1 }).abs()).fold(0.0, f64::max);
            assert!(off(&d) < 1e-6, "{straight}: {:?}", d.state());
            (0..5).for_each(|_| d.tick());
            assert!(off(&d) < 0.15, "{straight}: {:?}", d.state());
        }
    }

    #[test]
    fn it_can_be_drawn() {
        let Some(robot) = robot() else { return };
        let d = Duck::new(&robot, &robot.join("hd1910/1910_m6.json"), "hd1910", false, frozen_legs()).unwrap();
        let (look, bodies) = (d.look(), d.poses().len() / 7);
        assert!(look.pieces.len() > 20 && bodies > 14, "{} pieces, {bodies} bodies", look.pieces.len());
        assert!(look.pieces.iter().all(|p| p.body < bodies && p.mesh < look.meshes.len()));
        for m in &look.meshes {
            let corners = (m.corners.len() / 3) as u32;
            assert!(m.triangles.len() > 30 && m.triangles.iter().all(|i| *i < corners));
            assert!(m.corners.iter().all(|x| x.abs() < 0.2), "a part of the duck is not 20 cm long");
        }
        // It is drawn where it says it is: body 1 is the trunk.
        let (p, s) = (&d.poses()[7..14], d.state());
        let yaw = (2.0 * (p[3] * p[6] + p[4] * p[5])).atan2(1.0 - 2.0 * (p[5] * p[5] + p[6] * p[6]));
        assert!((p[0] - s.x).abs() < 1e-6 && (p[1] - s.y).abs() < 1e-6 && (yaw - s.yaw).abs() < 1e-6, "{p:?} {s:?}");
    }

    #[test]
    fn a_fallen_duck_stays_down_until_reset() {
        let Some(robot) = robot() else { return };
        let mut d = Duck::new(&robot, &robot.join("hd1910/1910_m6.json"), "hd1910", false, frozen_legs()).unwrap();
        let start = d.state().clone();
        assert!(start.x.abs() < 1e-9 && start.y.abs() < 1e-9 && start.yaw.abs() < 1e-9, "{start:?}");
        let ticks = (0..500).take_while(|_| { d.tick(); !d.fallen() }).count();
        assert!(ticks > 0 && d.fallen(), "still up after {ticks} ticks");
        let down = d.state().clone();
        assert!(down.tilt > 0.5, "{down:?}");
        d.tick();
        assert_eq!(d.state(), &down);
        d.reset();
        assert!(!d.fallen() && d.state().tilt < 0.2 && d.state().x.abs() < 1e-9, "{:?}", d.state());
    }
}
