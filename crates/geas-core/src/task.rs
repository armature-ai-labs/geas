// SPDX-License-Identifier: Apache-2.0
// Ports the microDuck tasks from microduck-replica's mjlab configuration (software/training,
// Apache-2.0, by the microduck-replica authors). See NOTICE.
//! What a task is made of, and the facts about the microDuck that every task shares. The numbers of each
//! task are in tasks/*.toml, read by `task_file`; see docs/task-files.md.

use crate::task_file::{Curriculum, TaskFile};

/// Joint name -> default (HOME_FRAME) position.
pub const HOME: &[(&str, f64)] = &[
    ("left_hip_yaw", 0.0),
    ("left_hip_roll", -0.0873),
    ("left_hip_pitch", -0.4579),
    ("left_knee", -0.0049),
    ("left_ankle", 0.4530),
    ("neck_pitch", 0.3491),
    ("head_pitch", 0.3491),
    ("head_yaw", 0.0),
    ("head_roll", 0.0),
    ("right_hip_yaw", 0.0),
    ("right_hip_roll", 0.0873),
    ("right_hip_pitch", 0.4579),
    ("right_knee", 0.0049),
    ("right_ankle", -0.4530),
];

pub const HEAD_JOINTS: [&str; 4] = ["neck_pitch", "head_pitch", "head_yaw", "head_roll"];
pub const HEAD_BODIES: [&str; 5] = [
    "neck",
    "neck_pitch",
    "yaw_roll_motion",
    "bottom_head_shell",
    "bearing_roll",
];
pub const HEAD_BODY_ALT: &str = "jaw_soft"; // regex "(bottom_head_shell|jaw_soft)"
pub const ROOT_BODY: &str = "trunk_base";
pub const FEET_SITES: [&str; 2] = ["left_foot", "right_foot"];
pub const FEET_GEOMS: [&str; 2] = ["left_foot_collision", "right_foot_collision"];

/// Joints a real duck lets travel less than the MuJoCo model does (rad): its controller holds the
/// servo targets inside these. From the calibration defaults in Armature-Duck-2.0-Firmware
/// (studio/commit.py, LIMITS_DEG). Every other joint uses the model's range.
pub const REAL_LIMITS: &[(&str, f64, f64)] = &[
    ("left_ankle", -1.2217304763960306, 1.2217304763960306),
    ("head_roll", -0.3490658503988659, 0.3490658503988659),
    ("right_ankle", -1.2217304763960306, 1.2217304763960306),
];

/// Per-joint posture std (std_standing, std_walking) by joint-name substring.
pub fn posture_std(name: &str) -> (f64, f64) {
    if name.contains("hip_yaw") {
        (0.1, 0.3)
    } else if name.contains("hip_roll") {
        (0.05, 0.05)
    } else if name.contains("hip_pitch") {
        (0.15, 0.4)
    } else if name.contains("knee") {
        (0.15, 0.4)
    } else if name.contains("ankle") {
        (0.1, 0.25)
    } else {
        (f64::NAN, f64::NAN)
    }
}

/// Which task the env runs. Both share the robot, actuators, observations and DR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskKind {
    /// `Mjlab-Velocity-Flat-MicroDuck(-HD1910)`: walk and turn.
    Velocity,
    /// `Mjlab-StandUp-Flat-MicroDuck`: get up from face down / face up / sitting, hold a stand.
    StandUp,
}

/// Stand-up trunk height targets (m), see docs/standup-spec.md.
pub const STAND_Z: f64 = 0.115;
pub const SIT_Z: f64 = 0.060;
/// Sitting keyframe (the sit policy's end state), by joint name. Others stay at HOME.
pub const SITTING_OVERRIDES: &[(&str, f64)] = &[
    ("left_hip_roll", 0.0),
    ("left_hip_pitch", -0.4079),
    ("left_knee", 1.35),
    ("left_ankle", 0.0),
    ("right_hip_roll", 0.0),
    ("right_hip_pitch", 0.4079),
    ("right_knee", -1.35),
    ("right_ankle", 0.0),
];

/// Stand-up specific settings (Mjlab-StandUp-Flat-MicroDuck @ replica 034bb0c).
#[derive(Clone, Debug)]
pub struct StandUpCfg {
    /// Reset mix: face down, face up, sitting, standing (normalised).
    pub ground_mix: [f64; 4],
    pub prone_z: (f64, f64),
    pub sit_z: (f64, f64),
    pub stand_z: (f64, f64),
    pub face_up_roll_max: f64,
    pub sit_joint_noise_std: f64,
    pub sit_tilt_max: f64,
    pub w_pose_legs: f64,
    pub std_pose_legs: f64,
    pub w_head_bias: f64,
    pub head_bias_tau_s: f64,
    pub w_pose_l1: f64,
    pub w_height: f64,
    pub std_height: f64,
    pub w_height_sharp: f64,
    pub std_height_sharp: f64,
    pub w_height_l1: f64,
    pub w_com_up: f64,
    pub com_up_max_z: f64,
    pub w_gentle: f64,
    pub w_arrival: f64,
    pub w_upright_lin: f64,
    pub w_upright_sharp: f64,
    pub std_upright_sharp: f64,
    pub w_composite: f64,
    pub composite_std: (f64, f64, f64), // height, upright, pose
    pub w_body_track: f64,
    pub body_track_z_std: f64,
    pub body_track_angle_std: f64,
    pub w_torque_rate: f64,
    /// Upright gate used by arrival_damping and head_pose_bias: height (low, high), tilt deg (full, zero).
    pub gate_z: (f64, f64),
    pub gate_tilt_deg: (f64, f64),
    /// Roll-then-kneel get-up shaping (task "standup-roll", for weak servos such as XL330). Off (0) in
    /// the replica task. While lying (cos tilt below `lying_cos`), reward being on the side or face down
    /// over lying on the back, and reward legs folded toward the sitting pose (knees under the body).
    pub w_side: f64,
    pub w_tuck: f64,
    pub std_tuck: f64,
    /// Lying gate: 1 below cos(tilt) = .0, 0 above .1.
    pub lying_cos: (f64, f64),
    /// action_rate_l2 is multiplied by this while lying (1 = unchanged), so short bursts are allowed.
    pub lying_action_rate_scale: f64,
    /// pose_stand_legs and pose_stand_l1 are multiplied by this while lying (1 = unchanged), so they
    /// do not fight the tuck.
    pub lying_pose_scale: f64,
    /// If true, roll_to_side and tuck_to_kneel pay for progress only (potential-based shaping,
    /// w * (gamma * phi' - phi) per tick; with gamma 1 it sums to w * (phi_end - phi_start)), so resting on a side
    /// or in a kneel earns nothing. phi is 1 whenever the robot is not lying, so standing up never
    /// lowers it. False: the level rewards of "standup-roll" (v1).
    pub shaping_progress: bool,
    pub shaping_gamma: f64,
    /// Joint speed limit (task "standup-smooth"): penalty w * sum over leg joints of
    /// max(|qdot| - joint_vel_max, 0)^2. Off (0) elsewhere. joint_vel_max is a planning value
    /// (about half the XL330 no-load speed) until the servo bench test gives a measured one.
    pub w_joint_vel: f64,
    pub joint_vel_max: f64,
}


#[derive(Clone, Debug)]
pub struct TaskCfg {
    pub kind: TaskKind,
    pub su: StandUpCfg,
    pub body_zero_prob: f64,
    pub timestep: f64,
    pub decimation: usize,
    pub episode_ticks: u32,
    pub soft_limit_factor: f64,
    /// Hold joint targets inside the real duck's limits (`REAL_LIMITS`, else the model's range) and
    /// count the limit penalty from there. The model's joint stops stay where they are: the real
    /// limit is in the controller, there is nothing to lean on.
    pub real_limits: bool,
    /// Stand with every joint at zero (straight legs, level head) instead of [`HOME`]. Actions and joint readings
    /// count from the standing pose, so a policy only works with the one it was trained with.
    pub straight_legs: bool,
    // command ranges
    pub lin_vel_x: (f64, f64),
    pub lin_vel_y: (f64, f64),
    pub ang_vel_z: (f64, f64),
    pub twist_resample_s: (f64, f64),
    pub rel_standing: f64,
    pub rel_turn_in_place: f64,
    pub rel_forward: f64,
    /// Share of the speed commands scaled down to `slow_scale`, for practice at slow speeds. 0: off.
    pub rel_slow: f64,
    pub slow_scale: f64,
    /// Speed commands smaller than this (m/s plus rad/s) become "stand still". 0: off.
    pub min_twist: f64,
    pub head_ranges: [(f64, f64); 4],
    pub head_resample_s: (f64, f64),
    pub body_ranges: [(f64, f64); 6],
    pub body_resample_s: (f64, f64),
    // noise / delays
    pub noise_ang_vel: f64,
    pub noise_gravity: f64,
    pub noise_joint_pos: f64,
    pub noise_joint_vel: f64,
    pub imu_lag_update_period: u32,
    pub imu_misalign_max_deg: f64,
    pub act_delay_lag: (usize, usize),
    // domain randomisation
    pub encoder_bias: f64,
    pub foot_friction: (f64, f64),
    pub base_com_startup: [f64; 3],
    pub com_reset: f64,
    pub head_com_reset: f64,
    pub mass_inertia_alpha: (f64, f64),
    pub friction_scale: (f64, f64),
    pub armature_scale: (f64, f64),
    pub push_interval_s: (f64, f64),
    pub push_vel: f64,
    pub reset_z: (f64, f64),
    // rewards (weights; mjlab multiplies every term by step dt)
    pub w_track_lin: f64,
    pub std_track_lin: f64,
    pub w_track_ang: f64,
    pub std_track_ang: f64,
    /// Sharper tracking of the speed averaged over `slow_track_tau` seconds, about one stride, so that
    /// the sway of a step does not count but ignoring a slow command does. 0 weights: off.
    pub w_slow_lin: f64,
    pub std_slow_lin: f64,
    pub w_slow_ang: f64,
    pub std_slow_ang: f64,
    pub slow_track_tau: f64,
    pub w_upright: f64,
    pub std_upright: f64,
    pub w_pose: f64,
    pub walking_threshold: f64,
    pub w_body_ang_vel: f64,
    pub w_angmom: f64,
    pub w_dof_pos_limits: f64,
    pub w_action_rate: f64,
    pub w_air_time: f64,
    pub air_time_range: (f64, f64),
    pub w_foot_clearance: f64,
    pub w_foot_swing: f64,
    pub foot_target_height: f64,
    pub w_foot_slip: f64,
    pub w_self_collision: f64,
    pub w_head_pose: f64,
    pub std_head_pose: f64,
    pub command_threshold: f64,
    pub fell_over_angle: f64,
    /// Settings that change during training (`[curriculum]` in the task file).
    pub curriculum: Option<Curriculum>,
}

const SU_ZERO: StandUpCfg = StandUpCfg {
    ground_mix: [0.0; 4], prone_z: (0.0, 0.0), sit_z: (0.0, 0.0), stand_z: (0.0, 0.0), face_up_roll_max:
    0.0, sit_joint_noise_std: 0.0, sit_tilt_max: 0.0, w_pose_legs: 0.0, std_pose_legs: 0.0, w_head_bias:
    0.0, head_bias_tau_s: 0.0, w_pose_l1: 0.0, w_height: 0.0, std_height: 0.0, w_height_sharp: 0.0,
    std_height_sharp: 0.0, w_height_l1: 0.0, w_com_up: 0.0, com_up_max_z: 0.0, w_gentle: 0.0, w_arrival:
    0.0, w_upright_lin: 0.0, w_upright_sharp: 0.0, std_upright_sharp: 0.0, w_composite: 0.0, composite_std:
    (0.0, 0.0, 0.0), w_body_track: 0.0, body_track_z_std: 0.0, body_track_angle_std: 0.0, w_torque_rate:
    0.0, gate_z: (0.0, 0.0), gate_tilt_deg: (0.0, 0.0), w_side: 0.0, w_tuck: 0.0, std_tuck: 0.0, lying_cos:
    (0.0, 0.0), lying_action_rate_scale: 0.0, lying_pose_scale: 0.0, shaping_progress: false, shaping_gamma:
    0.0, w_joint_vel: 0.0, joint_vel_max: 0.0,
};
const ZERO: TaskCfg = TaskCfg {
    kind: TaskKind::Velocity, su: SU_ZERO, body_zero_prob: 0.0, timestep: 0.0, decimation: 0, episode_ticks:
    0, soft_limit_factor: 0.0, real_limits: false, straight_legs: false, lin_vel_x: (0.0, 0.0), lin_vel_y: (0.0, 0.0), ang_vel_z:
    (0.0, 0.0), twist_resample_s: (0.0, 0.0), rel_standing: 0.0, rel_turn_in_place: 0.0, rel_forward: 0.0,
    rel_slow: 0.0, slow_scale: 0.0, min_twist: 0.0, head_ranges: [(0.0, 0.0); 4], head_resample_s: (0.0,
    0.0), body_ranges: [(0.0, 0.0); 6], body_resample_s: (0.0, 0.0), noise_ang_vel: 0.0, noise_gravity: 0.0,
    noise_joint_pos: 0.0, noise_joint_vel: 0.0, imu_lag_update_period: 0, imu_misalign_max_deg: 0.0,
    act_delay_lag: (0, 0), encoder_bias: 0.0, foot_friction: (0.0, 0.0), base_com_startup: [0.0; 3],
    com_reset: 0.0, head_com_reset: 0.0, mass_inertia_alpha: (0.0, 0.0), friction_scale: (0.0, 0.0),
    armature_scale: (0.0, 0.0), push_interval_s: (0.0, 0.0), push_vel: 0.0, reset_z: (0.0, 0.0),
    w_track_lin: 0.0, std_track_lin: 0.0, w_track_ang: 0.0, std_track_ang: 0.0, w_slow_lin: 0.0,
    std_slow_lin: 0.0, w_slow_ang: 0.0, std_slow_ang: 0.0, slow_track_tau: 0.0, w_upright: 0.0, std_upright:
    0.0, w_pose: 0.0, walking_threshold: 0.0, w_body_ang_vel: 0.0, w_angmom: 0.0, w_dof_pos_limits: 0.0,
    w_action_rate: 0.0, w_air_time: 0.0, air_time_range: (0.0, 0.0), w_foot_clearance: 0.0, w_foot_swing:
    0.0, foot_target_height: 0.0, w_foot_slip: 0.0, w_self_collision: 0.0, w_head_pose: 0.0, std_head_pose:
    0.0, command_threshold: 0.0, fell_over_angle: 0.0,
    curriculum: None,
};

impl Default for TaskCfg {
    /// Walking, the built-in task `velocity`.
    fn default() -> Self {
        Self::for_kind(TaskKind::Velocity)
    }
}

impl TaskCfg {
    /// Where a joint stands (rad): what actions and joint readings count from.
    pub fn home(&self, joint: &str) -> f64 {
        if self.straight_legs {
            return 0.0;
        }
        HOME.iter().find(|h| h.0 == joint).map_or(0.0, |h| h.1)
    }

    /// A built-in task by name, such as "velocity" or "standup"; see `task_file` for tasks in files.
    pub fn for_name(name: &str) -> Option<Self> {
        TaskFile::builtin(name).map(|t| t.cfg)
    }

    pub fn for_kind(kind: TaskKind) -> Self {
        let name = match kind {
            TaskKind::Velocity => "velocity",
            TaskKind::StandUp => "standup",
        };
        Self::for_name(name).expect("built-in task")
    }

    /// What a task file does not hold: the control rate, which the real robot shares. Everything else
    /// is zero until a file sets it.
    pub(crate) fn empty(kind: TaskKind) -> Self {
        Self { kind, timestep: 0.005, decimation: 4, ..ZERO }
    }

    pub fn critic_dim(&self, nj: usize) -> usize {
        match self.kind {
            TaskKind::Velocity => critic_obs_dim(nj),
            TaskKind::StandUp => critic_obs_dim(nj) - 2, // no foot_height
        }
    }
}

/// Actor observation size: ang_vel 3 + gravity 3 + joint_pos J + joint_vel J + last_action J
/// + twist 3 + head 4 + body 6.
pub const fn actor_obs_dim(nj: usize) -> usize {
    3 + 3 + nj + nj + nj + 3 + 4 + 6
}

/// Critic observation size: lin_vel 3 + ang_vel 3 + gravity 3 + joint_pos J + joint_vel J
/// + last_action J + twist 3 + foot_height 2 + air_time 2 + contact 2 + contact_forces 6
/// + head 4 + body 6.
pub const fn critic_obs_dim(nj: usize) -> usize {
    3 + 3 + 3 + nj + nj + nj + 3 + 2 + 2 + 2 + 6 + 4 + 6
}
