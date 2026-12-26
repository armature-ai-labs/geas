// SPDX-License-Identifier: Apache-2.0
// Ports the microDuck tasks from microduck-replica's mjlab configuration (software/training,
// Apache-2.0, by the microduck-replica authors). See NOTICE.
//! Task config for `Mjlab-Velocity-Flat-MicroDuck-HD1910` (fanhao375/microduck-replica @ 034bb0c),
//! resolved from the replica's actual mjlab config (mjlab 1.3.0) on 13 Dec 2026.
//! Every number here comes from that dump; see docs/velocity-hd1910-spec.md.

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

impl TaskKind {
    pub fn by_name(s: &str) -> Option<Self> {
        match s {
            "velocity" | "walk" => Some(Self::Velocity),
            "standup" | "stand-up" | "stand_up" => Some(Self::StandUp),
            _ => None,
        }
    }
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

impl Default for StandUpCfg {
    fn default() -> Self {
        Self {
            ground_mix: [0.20, 0.00, 0.40, 0.40],
            prone_z: (0.05, 0.09),
            sit_z: (0.05, 0.09),
            stand_z: (0.11, 0.12),
            face_up_roll_max: std::f64::consts::FRAC_PI_2,
            sit_joint_noise_std: 0.12,
            sit_tilt_max: 10f64.to_radians(),
            w_pose_legs: 2.0,
            std_pose_legs: 0.5,
            w_head_bias: 0.0,
            head_bias_tau_s: 1.0,
            w_pose_l1: 1.25,
            w_height: 1.0,
            std_height: 0.04,
            w_height_sharp: 1.0,
            std_height_sharp: 0.015,
            w_height_l1: 7.5,
            w_com_up: 0.75,
            com_up_max_z: 0.125,
            w_gentle: 0.005,
            w_arrival: 0.0,
            w_upright_lin: 1.5,
            w_upright_sharp: 1.5,
            std_upright_sharp: 0.3,
            w_composite: 3.75,
            composite_std: (0.04, 0.40, 0.40),
            w_body_track: 0.0,
            body_track_z_std: 0.01,
            body_track_angle_std: 5f64.to_radians(),
            w_torque_rate: 0.0,
            gate_z: (0.09, 0.11),
            gate_tilt_deg: (20.0, 45.0),
            w_side: 0.0,
            w_tuck: 0.0,
            std_tuck: 0.5,
            lying_cos: (0.3, 0.7),
            lying_action_rate_scale: 1.0,
            lying_pose_scale: 1.0,
            shaping_progress: false,
            shaping_gamma: 0.99,
            w_joint_vel: 0.0,
            joint_vel_max: 5.0,
        }
    }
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
}

impl Default for TaskCfg {
    fn default() -> Self {
        Self {
            kind: TaskKind::Velocity,
            su: StandUpCfg::default(),
            body_zero_prob: 0.0,
            timestep: 0.005,
            decimation: 4,
            episode_ticks: 1000,
            soft_limit_factor: 0.9,
            real_limits: false,
            lin_vel_x: (-0.4, 0.4),
            lin_vel_y: (-0.3, 0.3),
            ang_vel_z: (-1.0, 1.0),
            twist_resample_s: (3.0, 8.0),
            rel_standing: 0.02,
            rel_turn_in_place: 0.15,
            rel_forward: 0.2,
            rel_slow: 0.0,
            slow_scale: 0.4,
            min_twist: 0.0,
            head_ranges: [(-0.05, 0.05), (-0.05, 0.05), (-0.07, 0.07), (-0.015, 0.015)],
            head_resample_s: (2.0, 5.0),
            body_ranges: [
                (-0.005, 0.005),
                (-0.005, 0.005),
                (-0.005, 0.005),
                (-0.05, 0.05),
                (-0.05, 0.05),
                (-0.05, 0.05),
            ],
            body_resample_s: (2.0, 5.0),
            noise_ang_vel: 0.03,
            noise_gravity: 0.01,
            noise_joint_pos: 0.001,
            noise_joint_vel: 0.25,
            imu_lag_update_period: 64,
            imu_misalign_max_deg: 6.0,
            act_delay_lag: (3, 6),
            encoder_bias: 0.015,
            foot_friction: (0.7, 1.3),
            // The replica config lists a +-2.5/2.5/3 cm "base_com" startup event, but its body list
            // is empty, so it changes nothing in mjlab (checked 13 Dec 2026). Kept at zero to match.
            base_com_startup: [0.0, 0.0, 0.0],
            com_reset: 0.003,
            head_com_reset: 0.003,
            mass_inertia_alpha: (-0.02564664719377529, 0.024395082084716024),
            friction_scale: (0.9, 1.1),
            armature_scale: (0.9, 1.1),
            push_interval_s: (3.0, 6.0),
            push_vel: 0.3,
            reset_z: (0.12, 0.13),
            w_track_lin: 2.0,
            std_track_lin: 0.1f64.sqrt(),
            w_track_ang: 2.0,
            std_track_ang: 0.5f64.sqrt(),
            w_slow_lin: 0.0,
            std_slow_lin: 0.1,
            w_slow_ang: 0.0,
            std_slow_ang: 0.25,
            slow_track_tau: 0.4,
            w_upright: 2.0,
            std_upright: 0.05f64.sqrt(),
            w_pose: 1.0,
            walking_threshold: 0.01,
            w_body_ang_vel: -0.05,
            w_angmom: -0.02,
            w_dof_pos_limits: -1.0,
            w_action_rate: -0.1,
            w_air_time: 3.0,
            air_time_range: (0.125, 0.3),
            w_foot_clearance: -2.0,
            w_foot_swing: -0.25,
            foot_target_height: 0.02,
            w_foot_slip: -0.1,
            w_self_collision: -1.0,
            w_head_pose: 2.0,
            std_head_pose: 0.5,
            command_threshold: 0.01,
            fell_over_angle: 1.2217304763960306,
        }
    }
}

impl TaskCfg {
    /// Task by name: "velocity", "standup" (replica task) or "standup-roll" (stand-up with the
    /// roll-then-kneel shaping, see docs/standup-spec.md).
    pub fn for_name(name: &str) -> Option<Self> {
        match name {
            "standup-roll" | "standup_roll" => Some(Self::standup_roll()),
            "standup-roll2" | "standup_roll2" => Some(Self::standup_roll2()),
            "standup-smooth" | "standup_smooth" => Some(Self::standup_smooth()),
            "velocity-real" | "velocity_real" => Some(Self::velocity_real()),
            _ => TaskKind::by_name(name).map(Self::for_kind),
        }
    }

    /// Walking for the real duck: `velocity` with joint targets held inside the real limits, a second,
    /// sharper tracking reward, and more practice at slow speeds and turning on the spot. With
    /// `velocity` the policies ignore slow commands: asked to turn at 0.25 rad/s they turn at 0.01, and
    /// sideways they reach a third of the asked speed (python/command_response.py, 26 Dec 2026). Same
    /// observations and curriculum.
    pub fn velocity_real() -> Self {
        Self { real_limits: true, w_slow_lin: 1.5, w_slow_ang: 1.5, rel_turn_in_place: 0.25, rel_slow: 0.3, min_twist: 0.05, ..Self::default() }
    }

    /// Stand-up plus roll-then-kneel shaping. Same observations, resets and curriculum as `standup`.
    pub fn standup_roll() -> Self {
        let mut c = Self::standup();
        c.su.w_side = 1.0;
        c.su.w_tuck = 2.0;
        c.su.lying_action_rate_scale = 0.25;
        c.su.lying_pose_scale = 0.25;
        c
    }

    /// v2 of the roll-then-kneel shaping: progress-only (potential-based) side and tuck rewards. v1
    /// paid every tick spent on a side or tucked, and at iteration 1500 the XL330 learned to roll and
    /// tuck and then rest there.
    pub fn standup_roll2() -> Self {
        let mut c = Self::standup_roll();
        c.su.shaping_progress = true;
        c.su.w_side = 2.0;
        c.su.w_tuck = 2.0;
        // Plain difference: resting anywhere earns exactly 0 from these terms. With 0.99 the standing
        // robot (phi = 1) paid a steady ~2.5/s, a needless drag on the state we want.
        c.su.shaping_gamma = 1.0;
        c
    }

    /// v3 for real gears: v2 plus a joint speed limit, no action-rate discount while lying, and a
    /// weaker push to rise fast. Target get-up time 1.5 to 3 s instead of 0.2 to 0.5 s.
    pub fn standup_smooth() -> Self {
        let mut c = Self::standup_roll2();
        c.su.w_joint_vel = -0.02;
        c.su.joint_vel_max = 5.0;
        c.su.lying_action_rate_scale = 1.0;
        c.su.w_com_up = 0.25;
        c.su.w_gentle = 0.02;
        c
    }

    pub fn for_kind(kind: TaskKind) -> Self {
        match kind {
            TaskKind::Velocity => Self::default(),
            TaskKind::StandUp => Self::standup(),
        }
    }

    /// `Mjlab-StandUp-Flat-MicroDuck`: built on mjlab's base velocity config, see docs/standup-spec.md.
    pub fn standup() -> Self {
        Self {
            kind: TaskKind::StandUp,
            episode_ticks: 300,
            lin_vel_x: (-0.01, 0.01),
            lin_vel_y: (-0.01, 0.01),
            ang_vel_z: (-0.05, 0.05),
            twist_resample_s: (6.0, 12.0),
            rel_standing: 0.0,
            rel_turn_in_place: 0.0,
            rel_forward: 0.2,
            body_zero_prob: 0.3,
            push_vel: 0.0, // push curriculum starts at 0
            w_track_lin: 0.0,
            w_track_ang: 0.0,
            w_upright: 0.0,
            w_pose: 0.0,
            w_air_time: 0.0,
            w_foot_clearance: 0.0,
            w_foot_swing: 0.0,
            w_foot_slip: 0.0,
            w_head_pose: 0.75,
            std_head_pose: 0.5,
            ..Self::default()
        }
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
