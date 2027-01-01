// SPDX-License-Identifier: Apache-2.0
//! Task files: what a robot should learn, in TOML instead of Rust. See docs/task-files.md.
//!
//! `FIELDS` is the one list of settings: the name in the file, what it means, which kind of task uses
//! it, which values make sense and where it lives in `TaskCfg`. Reading, checking and printing files
//! all go through it, so a setting cannot be accepted and then ignored.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use toml::Value;

use crate::task::{TaskCfg, TaskKind, HOME};

/// The tasks that come with Geas: name and file.
const BUILTIN: &[(&str, &str)] = &[
    ("velocity", include_str!("../tasks/velocity.toml")),
    ("velocity-real", include_str!("../tasks/velocity-real.toml")),
    ("velocity-straight", include_str!("../tasks/velocity-straight.toml")),
    ("standup", include_str!("../tasks/standup.toml")),
    ("standup-roll", include_str!("../tasks/standup-roll.toml")),
    ("standup-roll2", include_str!("../tasks/standup-roll2.toml")),
    ("standup-smooth", include_str!("../tasks/standup-smooth.toml")),
];
/// Control ticks per training iteration: `[curriculum]` counts in iterations.
pub const TICKS_PER_ITERATION: u64 = 24;
/// Control ticks per second (`timestep` x `decimation`), fixed: the real robot runs at this rate.
const TICKS_PER_S: f64 = 50.0;
/// Longest action delay the env's buffer holds, in physics steps.
const MAX_DELAY: f64 = 6.0;

/// How a setting is written in the file. Values travel as flat lists of numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Num,
    Bool,
    /// Seconds in the file, control ticks in the env.
    Seconds,
    /// `[low, high]`
    Range,
    /// `[low, high]` in whole numbers
    IntRange,
    Int,
    /// `[a, b, c, ...]`
    List(usize),
    /// `[[low, high], ...]`
    Ranges(usize),
}

impl Shape {
    fn len(self) -> usize {
        match self {
            Shape::Num | Shape::Bool | Shape::Seconds | Shape::Int => 1,
            Shape::Range | Shape::IntRange => 2,
            Shape::List(n) => n,
            Shape::Ranges(n) => 2 * n,
        }
    }

    fn describe(self) -> String {
        match self {
            Shape::Num => "a number".into(),
            Shape::Bool => "true or false".into(),
            Shape::Seconds => "a number of seconds".into(),
            Shape::Int => "a whole number".into(),
            Shape::Range => "[low, high]".into(),
            Shape::IntRange => "[low, high] in whole numbers".into(),
            Shape::List(n) => format!("a list of {n} numbers"),
            Shape::Ranges(n) => format!("a list of {n} [low, high] pairs"),
        }
    }
}

/// Which values make sense.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Any,
    /// Zero or more
    NonNeg,
    /// More than zero (widths and times that are divided by)
    Pos,
    /// 0 to 1
    Share,
    /// A reward: a negative weight is allowed but gets a warning
    Reward,
    /// A penalty: a positive weight is allowed but gets a warning
    Penalty,
    /// A penalty the env subtracts: a negative weight is allowed but gets a warning
    Minus,
    /// Action delay in physics steps
    Delay,
    /// Weights of which at least one is above zero
    Mix,
}

/// Which kinds of task use a setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum For {
    Both,
    Walk,
    GetUp,
}

pub struct Field {
    /// Name in the file, as `section.key`.
    pub path: &'static str,
    pub about: &'static str,
    pub shape: Shape,
    used_by: For,
    rule: Rule,
    get: fn(&TaskCfg) -> Vec<f64>,
    set: fn(&mut TaskCfg, &[f64]),
}

impl Field {
    pub fn applies_to(&self, kind: TaskKind) -> bool {
        match self.used_by {
            For::Both => true,
            For::Walk => kind == TaskKind::Velocity,
            For::GetUp => kind == TaskKind::StandUp,
        }
    }
}

macro_rules! num {
    ($path:literal, $used:ident, $rule:ident, $($f:ident).+, $about:literal) => {
        Field { path: $path, about: $about, shape: Shape::Num, used_by: For::$used, rule: Rule::$rule,
                get: |c| vec![c.$($f).+], set: |c, v| c.$($f).+ = v[0] }
    };
}
macro_rules! range {
    ($path:literal, $used:ident, $rule:ident, $($f:ident).+, $about:literal) => {
        Field { path: $path, about: $about, shape: Shape::Range, used_by: For::$used, rule: Rule::$rule,
                get: |c| vec![c.$($f).+.0, c.$($f).+.1], set: |c, v| c.$($f).+ = (v[0], v[1]) }
    };
}
macro_rules! flag {
    ($path:literal, $used:ident, $($f:ident).+, $about:literal) => {
        Field { path: $path, about: $about, shape: Shape::Bool, used_by: For::$used, rule: Rule::Any,
                get: |c| vec![f64::from(u8::from(c.$($f).+))], set: |c, v| c.$($f).+ = v[0] != 0.0 }
    };
}
macro_rules! ranges {
    ($path:literal, $n:literal, $used:ident, $($f:ident).+, $about:literal) => {
        Field { path: $path, about: $about, shape: Shape::Ranges($n), used_by: For::$used, rule: Rule::Any,
                get: |c| c.$($f).+.iter().flat_map(|r| [r.0, r.1]).collect(),
                set: |c, v| for i in 0..$n { c.$($f).+[i] = (v[2 * i], v[2 * i + 1]) } }
    };
}

/// Settings added after runs had already saved whole tasks. A file without one means what it meant then: off.
const ADDED_LATER: &[&str] = &["start.straight_legs"];

/// Every setting a task file can hold, in the order they are printed.
pub static FIELDS: &[Field] = &[
    Field {
        path: "episode.length_s", about: "Seconds before a robot starts over", shape: Shape::Seconds,
        used_by: For::Both, rule: Rule::Pos,
        get: |c| vec![f64::from(c.episode_ticks)], set: |c, v| c.episode_ticks = v[0] as u32,
    },
    num!("episode.fell_over_angle", Walk, Pos, fell_over_angle, "Lean that counts as a fall and ends the episode (rad)"),
    // limits
    flag!("limits.real_duck", Both, real_limits, "Hold joint targets inside the real duck's limits, and count the joint-limit penalty from there"),
    num!("limits.soft_fraction", Both, Share, soft_limit_factor, "Share of each joint's range that is free of the joint-limit penalty"),
    // start
    flag!("start.straight_legs", Walk, straight_legs, "Stand with every joint at zero instead of knees bent. A policy only works with the pose it was trained with"),
    range!("start.height", Walk, Any, reset_z, "Trunk height at the start (m)"),
    Field {
        path: "start.mix", about: "How often a robot starts face down, face up, sitting, standing (relative weights)",
        shape: Shape::List(4), used_by: For::GetUp, rule: Rule::Mix,
        get: |c| c.su.ground_mix.to_vec(), set: |c, v| c.su.ground_mix.copy_from_slice(v),
    },
    range!("start.lying_height", GetUp, Any, su.prone_z, "Trunk height when lying (m)"),
    range!("start.sitting_height", GetUp, Any, su.sit_z, "Trunk height when sitting (m)"),
    range!("start.standing_height", GetUp, Any, su.stand_z, "Trunk height when standing (m)"),
    num!("start.face_up_roll_max", GetUp, NonNeg, su.face_up_roll_max, "Largest roll to either side when face up (rad)"),
    num!("start.sitting_joint_noise", GetUp, NonNeg, su.sit_joint_noise_std, "Random change to every joint when sitting (rad, standard deviation)"),
    num!("start.sitting_tilt_max", GetUp, NonNeg, su.sit_tilt_max, "Largest lean when sitting or standing (rad)"),
    // commands
    range!("commands.forward", Both, Any, lin_vel_x, "Forward speed asked for (m/s)"),
    range!("commands.sideways", Both, Any, lin_vel_y, "Sideways speed asked for, left is positive (m/s)"),
    range!("commands.turn", Both, Any, ang_vel_z, "Turning speed asked for, left is positive (rad/s)"),
    range!("commands.new_speed_every_s", Both, Pos, twist_resample_s, "Seconds between new speed commands"),
    num!("commands.stand_still_share", Both, Share, rel_standing, "Share of speed commands that ask to stand still"),
    num!("commands.turn_on_spot_share", Both, Share, rel_turn_in_place, "Share that ask to turn on the spot"),
    num!("commands.straight_share", Both, Share, rel_forward, "Share that ask to walk straight forward"),
    num!("commands.slow_share", Both, Share, rel_slow, "Share scaled down to a slow speed (0: off)"),
    num!("commands.slow_scale", Both, NonNeg, slow_scale, "What a slow command is scaled by"),
    num!("commands.smallest", Both, NonNeg, min_twist, "Commands smaller than this become stand still (m/s plus rad/s, 0: off)"),
    ranges!("commands.head", 4, Both, head_ranges, "Head pose asked for: neck pitch, head pitch, yaw, roll (rad)"),
    range!("commands.new_head_every_s", Both, Pos, head_resample_s, "Seconds between new head poses"),
    ranges!("commands.body", 6, Both, body_ranges, "Body pose asked for: x, y, z (m), roll, pitch, yaw (rad)"),
    range!("commands.new_body_every_s", Both, Pos, body_resample_s, "Seconds between new body poses"),
    num!("commands.no_body_pose_share", Both, Share, body_zero_prob, "Share of body poses that are plain upright"),
    // sensors
    num!("sensors.ang_vel_noise", Both, NonNeg, noise_ang_vel, "Gyro noise (rad/s, either way)"),
    num!("sensors.gravity_noise", Both, NonNeg, noise_gravity, "Noise on the measured down direction"),
    num!("sensors.joint_pos_noise", Both, NonNeg, noise_joint_pos, "Joint position noise (rad)"),
    num!("sensors.joint_vel_noise", Both, NonNeg, noise_joint_vel, "Joint speed noise (rad/s)"),
    num!("sensors.joint_zero_error", Both, NonNeg, encoder_bias, "Error in each joint's zero, fixed per robot (rad)"),
    num!("sensors.imu_mount_error_deg", Both, NonNeg, imu_misalign_max_deg, "Largest tilt of the IMU on its mount, fixed per robot (degrees)"),
    Field {
        path: "sensors.imu_delay_every_ticks", about: "Control ticks between new draws of the IMU's delay",
        shape: Shape::Int, used_by: For::Both, rule: Rule::Pos,
        get: |c| vec![f64::from(c.imu_lag_update_period)], set: |c, v| c.imu_lag_update_period = v[0] as u32,
    },
    Field {
        path: "sensors.action_delay", about: "Delay before a joint target acts, in physics steps of 5 ms",
        shape: Shape::IntRange, used_by: For::Both, rule: Rule::Delay,
        get: |c| vec![c.act_delay_lag.0 as f64, c.act_delay_lag.1 as f64],
        set: |c, v| c.act_delay_lag = (v[0] as usize, v[1] as usize),
    },
    // randomise
    range!("randomise.foot_friction", Both, NonNeg, foot_friction, "Grip of the feet (friction coefficient)"),
    num!("randomise.trunk_com", Both, NonNeg, com_reset, "Shift of the trunk's centre of mass (m, either way)"),
    num!("randomise.head_com", Both, NonNeg, head_com_reset, "Shift of the head's centre of mass (m, either way)"),
    range!("randomise.trunk_mass_log", Both, Any, mass_inertia_alpha, "Trunk mass and inertia: mass times exp(2 x this)"),
    range!("randomise.servo_friction", Both, NonNeg, friction_scale, "Servo friction, times the servo model's"),
    range!("randomise.servo_inertia", Both, NonNeg, armature_scale, "Rotor inertia, times the servo model's"),
    range!("randomise.push_every_s", Both, Pos, push_interval_s, "Seconds between pushes"),
    num!("randomise.push_speed", Both, NonNeg, push_vel, "Speed a push adds (m/s, either way, forward and sideways)"),
    // rewards: walking. The keys are the term names shown in the training log and the app.
    num!("rewards.track_lin.weight", Walk, Reward, w_track_lin, "Walk at the asked speed"),
    num!("rewards.track_lin.std", Walk, Pos, std_track_lin, "Speed error at which this fades (m/s)"),
    num!("rewards.track_ang.weight", Walk, Reward, w_track_ang, "Turn at the asked speed"),
    num!("rewards.track_ang.std", Walk, Pos, std_track_ang, "Turning error at which this fades (rad/s)"),
    num!("rewards.slow_track_lin.weight", Walk, Reward, w_slow_lin, "Hold the asked speed on average over a stride (0: off)"),
    num!("rewards.slow_track_lin.std", Walk, Pos, std_slow_lin, "Average speed error at which this fades (m/s)"),
    num!("rewards.slow_track_ang.weight", Walk, Reward, w_slow_ang, "Hold the asked turn on average over a stride (0: off)"),
    num!("rewards.slow_track_ang.std", Walk, Pos, std_slow_ang, "Average turning error at which this fades (rad/s)"),
    num!("rewards.slow_track_lin.over_s", Walk, Pos, slow_track_tau, "Seconds the averages run over, for slow_track_ang too"),
    num!("rewards.upright.weight", Walk, Reward, w_upright, "Keep the trunk upright"),
    num!("rewards.upright.std", Walk, Pos, std_upright, "Lean at which this fades (as a share of gravity)"),
    num!("rewards.pose.weight", Walk, Reward, w_pose, "Stay near the home pose, loosely while walking"),
    num!("rewards.pose.walking_above", Walk, NonNeg, walking_threshold, "Command size that counts as walking (m/s plus rad/s)"),
    num!("rewards.body_ang_vel.weight", Both, Penalty, w_body_ang_vel, "Rolling and pitching of the trunk"),
    num!("rewards.angmom.weight", Walk, Penalty, w_angmom, "Swinging the whole body"),
    num!("rewards.dof_pos_limits.weight", Both, Penalty, w_dof_pos_limits, "Joints close to their limits"),
    num!("rewards.action_rate.weight", Walk, Penalty, w_action_rate, "Sudden changes of the joint targets"),
    num!("rewards.air_time.weight", Walk, Reward, w_air_time, "Real steps: each foot in the air for a while"),
    range!("rewards.air_time.range_s", Walk, NonNeg, air_time_range, "Time in the air that counts (s)"),
    num!("rewards.foot_clearance.weight", Walk, Penalty, w_foot_clearance, "Moving a foot at the wrong height"),
    num!("rewards.foot_clearance.height", Walk, Pos, foot_target_height, "Height a swinging foot should reach, for foot_swing too (m)"),
    num!("rewards.foot_clearance.active_above", Walk, NonNeg, command_threshold, "Command size from which the four foot terms count (m/s plus rad/s)"),
    num!("rewards.foot_swing.weight", Walk, Penalty, w_foot_swing, "Steps that peak too high or too low"),
    num!("rewards.foot_slip.weight", Walk, Penalty, w_foot_slip, "Feet sliding on the floor"),
    num!("rewards.self_collision.weight", Walk, Penalty, w_self_collision, "The robot touching itself"),
    num!("rewards.head_pose.weight", Walk, Reward, w_head_pose, "Hold the asked head pose"),
    num!("rewards.head_pose.std", Walk, Pos, std_head_pose, "Head joint error at which this fades (rad)"),
    // rewards: getting up
    num!("rewards.pose_stand_legs.weight", GetUp, Reward, su.w_pose_legs, "Legs in the standing pose"),
    num!("rewards.pose_stand_legs.std", GetUp, Pos, su.std_pose_legs, "Joint error at which this fades (rad)"),
    num!("rewards.head_pose_tracking.weight", GetUp, Reward, w_head_pose, "Hold the asked head pose"),
    num!("rewards.head_pose_tracking.std", GetUp, Pos, std_head_pose, "Head joint error at which this fades (rad)"),
    num!("rewards.head_pose_bias.weight", GetUp, Minus, su.w_head_bias, "Lasting head pose error, once upright (counted as a penalty)"),
    num!("rewards.head_pose_bias.over_s", GetUp, Pos, su.head_bias_tau_s, "Seconds the error is averaged over"),
    num!("rewards.pose_stand_l1.weight", GetUp, Minus, su.w_pose_l1, "Distance of the legs from the standing pose (counted as a penalty)"),
    num!("rewards.height_stand.weight", GetUp, Reward, su.w_height, "Trunk at standing height"),
    num!("rewards.height_stand.std", GetUp, Pos, su.std_height, "Height error at which this fades (m)"),
    num!("rewards.height_stand_sharp.weight", GetUp, Reward, su.w_height_sharp, "Trunk exactly at standing height"),
    num!("rewards.height_stand_sharp.std", GetUp, Pos, su.std_height_sharp, "Height error at which this fades (m)"),
    num!("rewards.height_stand_l1.weight", GetUp, Minus, su.w_height_l1, "Distance from standing height (counted as a penalty)"),
    num!("rewards.com_upward_velocity.weight", GetUp, Reward, su.w_com_up, "Moving up"),
    num!("rewards.com_upward_velocity.below", GetUp, NonNeg, su.com_up_max_z, "Only below this trunk height (m)"),
    num!("rewards.gentle_rise.weight", GetUp, Minus, su.w_gentle, "Jerky up and down movement (counted as a penalty)"),
    num!("rewards.arrival_damping.weight", GetUp, Penalty, su.w_arrival, "Wobbling once upright"),
    num!("rewards.upright_linear.weight", GetUp, Reward, su.w_upright_lin, "Trunk upright, from any lean"),
    num!("rewards.upright_sharp.weight", GetUp, Reward, su.w_upright_sharp, "Trunk exactly upright, once risen"),
    num!("rewards.upright_sharp.std", GetUp, Pos, su.std_upright_sharp, "Lean at which this fades (rad)"),
    num!("rewards.standing_composite.weight", GetUp, Reward, su.w_composite, "Height, lean and legs all right at once"),
    Field {
        path: "rewards.standing_composite.std", about: "Errors at which this fades: height (m), lean (rad), legs (rad)",
        shape: Shape::List(3), used_by: For::GetUp, rule: Rule::Pos,
        get: |c| vec![c.su.composite_std.0, c.su.composite_std.1, c.su.composite_std.2],
        set: |c, v| c.su.composite_std = (v[0], v[1], v[2]),
    },
    num!("rewards.body_pose_tracking.weight", GetUp, Reward, su.w_body_track, "Hold the asked body height, roll and pitch"),
    num!("rewards.body_pose_tracking.height_std", GetUp, Pos, su.body_track_z_std, "Height error at which this fades (m)"),
    num!("rewards.body_pose_tracking.angle_std", GetUp, Pos, su.body_track_angle_std, "Roll or pitch error at which this fades (rad)"),
    num!("rewards.action_rate_l2.weight", GetUp, Penalty, w_action_rate, "Sudden changes of the joint targets"),
    num!("rewards.joint_torque_rate_l2.weight", GetUp, Penalty, su.w_torque_rate, "Sudden changes of the joint torques"),
    num!("rewards.angular_momentum.weight", GetUp, Penalty, w_angmom, "Swinging the whole body"),
    num!("rewards.self_collisions.weight", GetUp, Penalty, w_self_collision, "The robot touching itself"),
    num!("rewards.roll_to_side.weight", GetUp, Reward, su.w_side, "While lying: roll off the back (0: off)"),
    num!("rewards.tuck_to_kneel.weight", GetUp, Reward, su.w_tuck, "While lying: fold the legs under the body (0: off)"),
    num!("rewards.tuck_to_kneel.std", GetUp, Pos, su.std_tuck, "Joint error at which this fades (rad)"),
    num!("rewards.joint_speed_limit.weight", GetUp, Penalty, su.w_joint_vel, "Leg joints faster than the limit (0: off)"),
    num!("rewards.joint_speed_limit.above", GetUp, NonNeg, su.joint_vel_max, "The speed limit (rad/s)"),
    // details of the get-up rewards
    range!("upright_gate.height", GetUp, Any, su.gate_z, "Trunk heights between which 'once upright' fades in (m)"),
    range!("upright_gate.tilt_deg", GetUp, NonNeg, su.gate_tilt_deg, "Leans between which it fades out (degrees)"),
    range!("lying.cos_tilt", GetUp, Any, su.lying_cos, "'Lying' is full below the first cosine of the lean and gone above the second"),
    num!("lying.action_rate_scale", GetUp, NonNeg, su.lying_action_rate_scale, "What action_rate_l2 is multiplied by while lying"),
    num!("lying.pose_scale", GetUp, NonNeg, su.lying_pose_scale, "What the two leg pose terms are multiplied by while lying"),
    flag!("lying.progress_only", GetUp, su.shaping_progress, "roll_to_side and tuck_to_kneel pay for progress, not for staying there"),
    num!("lying.progress_discount", GetUp, Share, su.shaping_gamma, "Discount of that progress (1: resting earns exactly nothing)"),
];

fn field(path: &str) -> Option<usize> {
    FIELDS.iter().position(|f| f.path == path)
}

/// One setting that changes during training: value from each control tick on.
#[derive(Clone, Debug, PartialEq)]
pub struct Stages {
    field: usize,
    at: Vec<(u64, Vec<f64>)>,
}

/// Settings that change during training.
pub type Curriculum = Arc<Vec<Stages>>;

/// Set every staged setting to its value at control tick `step`.
pub(crate) fn apply_curriculum(cfg: &mut TaskCfg, step: u64) {
    let Some(cur) = cfg.curriculum.clone() else { return };
    for s in cur.iter() {
        let (_, v) = s.at.iter().rev().find(|(t, _)| step >= *t).unwrap_or(&s.at[0]);
        (FIELDS[s.field].set)(cfg, v);
    }
}

#[derive(Clone, Debug)]
pub struct TaskFile {
    pub name: String,
    pub title: String,
    pub about: String,
    /// The task this one starts from.
    pub base: Option<String>,
    /// Training iterations to start with, a suggestion.
    pub iterations: u32,
    pub cfg: TaskCfg,
    /// Allowed, but probably not meant.
    pub warnings: Vec<String>,
}

pub fn builtin_names() -> impl Iterator<Item = &'static str> {
    BUILTIN.iter().map(|b| b.0)
}

pub fn kind_name(k: TaskKind) -> &'static str {
    match k {
        TaskKind::Velocity => "walk",
        TaskKind::StandUp => "get-up",
    }
}

fn builtin_key(name: &str) -> Option<&'static str> {
    let n = name.replace('_', "-");
    let n = match n.as_str() {
        "walk" => "velocity",
        "stand-up" => "standup",
        x => x,
    };
    BUILTIN.iter().map(|b| b.0).find(|b| *b == n)
}

impl TaskFile {
    /// A built-in task by name, or a task file by path (anything ending in .toml).
    pub fn load(spec: &str) -> Result<Self, String> {
        if spec.ends_with(".toml") {
            return Self::read(Path::new(spec), 0);
        }
        Self::builtin(spec).ok_or_else(|| {
            format!(
                "unknown task {spec:?}: use one of {}, or the path of a task file (.toml)",
                builtin_names().collect::<Vec<_>>().join(", ")
            )
        })
    }

    pub fn builtin(name: &str) -> Option<Self> {
        static ALL: OnceLock<Vec<TaskFile>> = OnceLock::new();
        let key = builtin_key(name)?;
        let all = ALL.get_or_init(|| {
            let mut done: Vec<TaskFile> = Vec::new();
            // Bases come before the tasks that build on them.
            for (name, text) in BUILTIN {
                let base = |b: &str| {
                    done.iter().find(|t| t.name == b).cloned().ok_or_else(|| format!("base {b:?} is not above it"))
                };
                let t = parse(text, &base).unwrap_or_else(|e| panic!("built-in task {name}: {e}"));
                assert_eq!(t.name, *name, "built-in task file name");
                done.push(t);
            }
            done
        });
        all.iter().find(|t| t.name == key).cloned()
    }

    fn read(path: &Path, depth: u32) -> Result<Self, String> {
        let at = |e: String| format!("{}: {e}", path.display());
        if depth > 8 {
            return Err(at("too many tasks built on each other (does one build on itself?)".into()));
        }
        let text = std::fs::read_to_string(path).map_err(|e| at(e.to_string()))?;
        let dir: PathBuf = path.parent().unwrap_or(Path::new(".")).into();
        let base = |b: &str| {
            if b.ends_with(".toml") {
                Self::read(&dir.join(b), depth + 1)
            } else {
                Self::load(b)
            }
        };
        parse(&text, &base).map_err(at)
    }

    fn stages(&self) -> &[Stages] {
        self.cfg.curriculum.as_deref().map_or(&[], Vec::as_slice)
    }

    /// The whole task as one file that builds on nothing, with every setting explained.
    pub fn render(&self) -> String {
        let q = |s: &str| Value::String(s.into()).to_string();
        let mut o = format!(
            "schema = 1\nname = {}\ntitle = {}\nabout = {}\nkind = {}\niterations = {}\n",
            q(&self.name), q(&self.title), q(&self.about), q(kind_name(self.cfg.kind)), self.iterations
        );
        let mut section = "";
        let staged = |i: usize| self.stages().iter().any(|s| s.field == i);
        let mut shown: Vec<usize> = Vec::new();
        for (i, f) in FIELDS.iter().enumerate() {
            if !f.applies_to(self.cfg.kind) || shown.contains(&i) {
                continue;
            }
            let sec = f.path.rsplit_once('.').unwrap().0;
            if sec != section {
                section = sec;
                o += &format!("\n[{sec}]\n");
            }
            // A section is printed once, with everything in it.
            for (j, g) in FIELDS.iter().enumerate() {
                let (s, key) = g.path.rsplit_once('.').unwrap();
                if s != sec || !g.applies_to(self.cfg.kind) {
                    continue;
                }
                shown.push(j);
                if staged(j) {
                    o += &format!("# {key}: changes during training, see [curriculum]. {}\n", g.about);
                } else {
                    o += &format!("{key} = {}  # {}\n", write(g.shape, &(g.get)(&self.cfg)), g.about);
                }
            }
        }
        if !self.stages().is_empty() {
            o += "\n# Settings that change during training: [from this iteration, value]\n[curriculum]\n";
            for s in self.stages().iter() {
                let f = &FIELDS[s.field];
                o += &format!("{:?} = [\n", f.path);
                for (t, v) in &s.at {
                    o += &format!("  [{}, {}],\n", t / TICKS_PER_ITERATION, write(f.shape, v));
                }
                o += "]\n";
            }
        }
        o
    }

    /// The iteration from which nothing changes any more.
    pub fn last_stage(&self) -> u64 {
        self.stages().iter().flat_map(|s| s.at.last()).map(|s| s.0 / TICKS_PER_ITERATION).max().unwrap_or(0)
    }

    /// What other programs need to know, as JSON.
    pub fn info(&self) -> serde_json::Value {
        let ranges = |step: u64| {
            let mut c = self.cfg.clone();
            apply_curriculum(&mut c, step);
            let pairs = |r: &[(f64, f64)]| r.iter().map(|x| [x.0, x.1]).collect::<Vec<_>>();
            serde_json::json!({
                "forward": [c.lin_vel_x.0, c.lin_vel_x.1], "sideways": [c.lin_vel_y.0, c.lin_vel_y.1],
                "turn": [c.ang_vel_z.0, c.ang_vel_z.1], "head": pairs(&c.head_ranges), "body": pairs(&c.body_ranges),
            })
        };
        serde_json::json!({
            "name": self.name, "title": self.title, "about": self.about, "kind": kind_name(self.cfg.kind),
            "base": self.base, "iterations": self.iterations, "last_stage": self.last_stage(),
            "builtin": builtin_key(&self.name).is_some(), "warnings": self.warnings,
            "home": HOME.iter().map(|h| self.cfg.home(h.0)).collect::<Vec<_>>(),
            "commands_start": ranges(0), "commands_end": ranges(u64::MAX),
        })
    }
}

/// Small letters, digits and dashes.
pub fn is_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 60
        && s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
        && !s.starts_with('-')
}

/// Leaves of nested tables as `a.b.c` and value.
fn leaves(prefix: &str, t: &toml::Table, out: &mut Vec<(String, Value)>) {
    for (k, v) in t {
        let p = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
        match v {
            Value::Table(t) => leaves(&p, t, out),
            v => out.push((p, v.clone())),
        }
    }
}

fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Float(x) if x.is_finite() => Some(*x),
        Value::Integer(i) => Some(*i as f64),
        _ => None,
    }
}

/// A value from the file as flat numbers.
fn read_value(shape: Shape, v: &Value) -> Option<Vec<f64>> {
    let list = |v: &Value, n: usize| -> Option<Vec<f64>> {
        let a = v.as_array().filter(|a| a.len() == n)?;
        a.iter().map(number).collect()
    };
    let whole = |v: Vec<f64>| v.iter().all(|x| x.fract() == 0.0 && *x >= 0.0 && *x < 1e9).then_some(v);
    match shape {
        Shape::Num => number(v).map(|x| vec![x]),
        Shape::Bool => v.as_bool().map(|b| vec![f64::from(u8::from(b))]),
        Shape::Seconds => number(v).filter(|x| (0.0..1e6).contains(x)).map(|x| vec![(x * TICKS_PER_S).round()]),
        Shape::Int => number(v).and_then(|x| whole(vec![x])),
        Shape::Range => list(v, 2),
        Shape::IntRange => list(v, 2).and_then(whole),
        Shape::List(n) => list(v, n),
        Shape::Ranges(n) => {
            let a = v.as_array().filter(|a| a.len() == n)?;
            Some(a.iter().map(|r| list(r, 2)).collect::<Option<Vec<_>>>()?.concat())
        }
    }
}

fn write(shape: Shape, v: &[f64]) -> String {
    let list = |v: &[f64]| format!("[{}]", v.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>().join(", "));
    match shape {
        Shape::Num => format!("{:?}", v[0]),
        Shape::Bool => (v[0] != 0.0).to_string(),
        Shape::Seconds => format!("{:?}", v[0] / TICKS_PER_S),
        Shape::Int => format!("{}", v[0]),
        Shape::IntRange => format!("[{}, {}]", v[0], v[1]),
        Shape::Range | Shape::List(_) => list(v),
        Shape::Ranges(_) => format!("[{}]", v.chunks(2).map(list).collect::<Vec<_>>().join(", ")),
    }
}

/// Is this value allowed? `Ok(Some(..))` is a warning.
fn check(f: &Field, v: &[f64]) -> Result<Option<String>, String> {
    debug_assert_eq!(v.len(), f.shape.len());
    if matches!(f.shape, Shape::Range | Shape::IntRange | Shape::Ranges(_)) {
        for r in v.chunks(2) {
            if r[0] > r[1] {
                return Err(format!("{} goes from high to low: [{:?}, {:?}]", f.path, r[0], r[1]));
            }
        }
    }
    let all = |ok: fn(f64) -> bool| v.iter().all(|x| ok(*x));
    let need = |ok: bool, what: &str| if ok { Ok(None) } else { Err(format!("{} must be {what}", f.path)) };
    match f.rule {
        Rule::Any => Ok(None),
        Rule::NonNeg => need(all(|x| x >= 0.0), "zero or more"),
        Rule::Pos => need(all(|x| x > 0.0), "more than zero"),
        Rule::Share => need(all(|x| (0.0..=1.0).contains(&x)), "between 0 and 1"),
        Rule::Delay => need(all(|x| (0.0..=MAX_DELAY).contains(&x)), "between 0 and 6"),
        Rule::Mix => need(all(|x| x >= 0.0) && v.iter().sum::<f64>() > 0.0, "zero or more, and not all zero"),
        Rule::Reward if v[0] < 0.0 => Ok(Some(format!(
            "{} is below zero, so the robot is paid to avoid this: {}", f.path, f.about
        ))),
        Rule::Penalty if v[0] > 0.0 => Ok(Some(format!(
            "{} is above zero, so the robot is paid for this: {}", f.path, f.about
        ))),
        Rule::Minus if v[0] < 0.0 => Ok(Some(format!(
            "{} is below zero, so the robot is paid for this: {}", f.path, f.about
        ))),
        Rule::Reward | Rule::Penalty | Rule::Minus => Ok(None),
    }
}

fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let next = (diag + usize::from(ca != *cb)).min(row[j] + 1).min(row[j + 1] + 1);
            diag = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[b.len()]
}

/// The setting called `path` for this kind of task, or why there is none.
fn find(path: &str, kind: TaskKind) -> Result<usize, String> {
    if let Some(i) = field(path) {
        if FIELDS[i].applies_to(kind) {
            return Ok(i);
        }
        let other = if kind == TaskKind::Velocity { TaskKind::StandUp } else { TaskKind::Velocity };
        return Err(format!("{path} does nothing in a {} task, only in a {} task", kind_name(kind), kind_name(other)));
    }
    let near = FIELDS
        .iter()
        .filter(|f| f.applies_to(kind))
        .map(|f| (distance(path, f.path), f.path))
        .min()
        .filter(|(d, _)| *d <= 2 + path.len() / 4);
    Err(match near {
        Some((_, p)) => format!("there is no setting {path}. Did you mean {p}?"),
        None => format!("there is no setting {path}"),
    })
}

fn parse(text: &str, load_base: &dyn Fn(&str) -> Result<TaskFile, String>) -> Result<TaskFile, String> {
    let mut t: toml::Table = text.parse().map_err(|e: toml::de::Error| e.to_string().trim_end().to_string())?;
    let mut bad: Vec<String> = Vec::new();
    match t.remove("schema") {
        Some(Value::Integer(1)) => {}
        Some(v) => return Err(format!("this file has schema {v}; this version of Geas reads schema 1")),
        None => bad.push("it must start with schema = 1".into()),
    }
    let mut take = |key: &str| match t.remove(key) {
        None => None,
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Some(_) => {
            bad.push(format!("{key} must be a text in quotes"));
            None
        }
    };
    let (name, title, about) = (take("name"), take("title"), take("about"));
    let (kind, base_name) = (take("kind"), take("base"));
    let kind = match kind.as_deref() {
        None => None,
        Some("walk") => Some(TaskKind::Velocity),
        Some("get-up") => Some(TaskKind::StandUp),
        Some(k) => {
            bad.push(format!("kind {k:?} is unknown: use \"walk\" or \"get-up\""));
            None
        }
    };
    let iterations = match t.remove("iterations") {
        None => None,
        Some(Value::Integer(n)) if (1..=1_000_000).contains(&n) => Some(n as u32),
        Some(_) => {
            bad.push("iterations must be a whole number from 1 to 1000000".into());
            None
        }
    };
    let name = match name {
        Some(n) if is_name(&n) => n,
        Some(n) => {
            bad.push(format!("name {n:?} may only have small letters, digits and dashes"));
            n
        }
        None => {
            bad.push("it needs a name".into());
            String::new()
        }
    };
    let base = base_name.as_deref().map(load_base).transpose().map_err(|e| format!("base: {e}"))?;
    let kind = match (&base, kind) {
        (Some(b), Some(k)) if b.cfg.kind != k => {
            return Err(format!("kind is {}, but its base {} is a {} task", kind_name(k), b.name, kind_name(b.cfg.kind)));
        }
        (Some(b), _) => b.cfg.kind,
        (None, Some(k)) => k,
        (None, None) => {
            bad.push("it needs a base (such as \"velocity\") or a kind".into());
            return Err(bad.join("\n  "));
        }
    };
    let mut cfg = base.as_ref().map_or_else(|| TaskCfg::empty(kind), |b| b.cfg.clone());
    let mut stages: Vec<Stages> = cfg.curriculum.as_deref().cloned().unwrap_or_default();
    let mut warnings = base.as_ref().map(|b| b.warnings.clone()).unwrap_or_default();

    let mut staged = Vec::new();
    match t.remove("curriculum") {
        Some(Value::Table(c)) => leaves("", &c, &mut staged),
        Some(_) => bad.push("curriculum must be a section: [curriculum]".into()),
        None => {}
    }
    let mut plain = Vec::new();
    leaves("", &t, &mut plain);
    let mut given: Vec<usize> = Vec::new();
    let mut value = |i: usize, v: &Value, bad: &mut Vec<String>| -> Option<Vec<f64>> {
        let f = &FIELDS[i];
        let Some(x) = read_value(f.shape, v) else {
            bad.push(format!("{} must be {}, not {v}", f.path, f.shape.describe()));
            return None;
        };
        match check(f, &x) {
            Err(e) => bad.push(e),
            Ok(Some(w)) => {
                warnings.retain(|x| !x.starts_with(&format!("{} is ", f.path)));
                warnings.push(w);
            }
            Ok(None) => {}
        }
        Some(x)
    };
    for (path, v) in &plain {
        match find(path, kind) {
            Err(e) => bad.push(e),
            Ok(i) => {
                given.push(i);
                if let Some(x) = value(i, v, &mut bad) {
                    (FIELDS[i].set)(&mut cfg, &x);
                    // A value set here stays, whatever stages the base had for it.
                    stages.retain(|s| s.field != i);
                }
            }
        }
    }
    for (path, v) in &staged {
        let i = match find(path, kind) {
            Ok(i) => i,
            Err(e) => {
                bad.push(format!("curriculum: {e}"));
                continue;
            }
        };
        if given.contains(&i) {
            bad.push(format!("{path} is set twice: with one value and in [curriculum]"));
            continue;
        }
        given.push(i);
        let mut at: Vec<(u64, Vec<f64>)> = Vec::new();
        for s in v.as_array().map(Vec::as_slice).unwrap_or_default() {
            let Some([Value::Integer(it), x]) = s.as_array().map(Vec::as_slice) else {
                at.clear();
                break;
            };
            let Some(x) = value(i, x, &mut bad) else { break };
            at.push(((*it).max(0) as u64 * TICKS_PER_ITERATION, x));
        }
        if at.first().is_none_or(|s| s.0 != 0) || at.windows(2).any(|w| w[0].0 >= w[1].0) {
            bad.push(format!("curriculum: {path} must be a list of [iteration, value], from iteration 0 up"));
            continue;
        }
        (FIELDS[i].set)(&mut cfg, &at[0].1);
        stages.retain(|s| s.field != i);
        stages.push(Stages { field: i, at });
    }
    if base.is_none() {
        let missing: Vec<_> = (0..FIELDS.len())
            .filter(|i| FIELDS[*i].applies_to(kind) && !given.contains(i) && !ADDED_LATER.contains(&FIELDS[*i].path))
            .map(|i| FIELDS[i].path)
            .collect();
        if !missing.is_empty() {
            bad.push(format!("without a base, every setting is needed. Missing: {}", missing.join(", ")));
        }
    }
    if !bad.is_empty() {
        return Err(bad.join("\n  "));
    }
    stages.sort_by_key(|s| s.field);
    cfg.curriculum = (!stages.is_empty()).then(|| Arc::new(stages));
    Ok(TaskFile {
        title: title.or(base.as_ref().map(|b| b.title.clone())).unwrap_or_else(|| name.clone()),
        about: about.or(base.as_ref().map(|b| b.about.clone())).unwrap_or_default(),
        iterations: iterations.or(base.as_ref().map(|b| b.iterations)).unwrap_or(3000),
        base: base_name,
        name,
        cfg,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{STANDUP_TERM_NAMES, TERM_NAMES_REAL};

    fn from(text: &str) -> Result<TaskFile, String> {
        parse(text, &|b| TaskFile::load(b))
    }

    /// Every setting's value at every stage, as one number (FNV-1a over the exact bits).
    fn fingerprint(t: &TaskFile) -> u64 {
        let mut steps: Vec<u64> = t.stages().iter().flat_map(|s| s.at.iter().map(|a| a.0)).collect();
        steps.sort_unstable();
        steps.dedup();
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for step in steps {
            let mut c = t.cfg.clone();
            apply_curriculum(&mut c, step);
            // Settings added since count only where a task uses them, so the older numbers still hold.
            let used = |f: &&Field| f.applies_to(c.kind) && (!ADDED_LATER.contains(&f.path) || (f.get)(&c) != [0.0]);
            for f in FIELDS.iter().filter(used) {
                for x in (f.get)(&c) {
                    for b in step.to_le_bytes().into_iter().chain(x.to_bits().to_le_bytes()) {
                        h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
                    }
                }
            }
        }
        h
    }

    /// The numbers checked bit for bit against the env before they moved out of Rust (31 Dec 2026).
    /// A change here changes what everyone's next run learns: make a new task instead, or, when the
    /// change is meant, say so in the changelog and update the number.
    #[test]
    fn the_built_in_tasks_have_not_changed() {
        let want = [
            ("velocity", 8_206_665_939_904_285_795_u64),
            ("velocity-real", 3_871_427_552_054_043_350),
            ("velocity-straight", 14_300_346_799_096_644_118),
            ("standup", 4_096_808_031_560_250_627),
            ("standup-roll", 9_731_238_507_945_303_942),
            ("standup-roll2", 6_390_476_535_255_251_407),
            ("standup-smooth", 12_304_927_891_692_679_669),
        ];
        let got: Vec<_> = builtin_names().map(|n| (n, fingerprint(&TaskFile::builtin(n).unwrap()))).collect();
        assert_eq!(got, want);
    }

    /// A run keeps its whole task. One saved before a setting existed still loads, with that setting off.
    #[test]
    fn a_task_saved_before_a_setting_existed_still_loads() {
        let now = TaskFile::builtin("velocity-real").unwrap();
        let old: String = now.render().lines().filter(|l| !l.starts_with("straight_legs")).map(|l| format!("{l}\n")).collect();
        assert_ne!(old, now.render());
        assert_eq!(fingerprint(&from(&old).unwrap()), fingerprint(&now));
    }

    #[test]
    fn each_setting_moves_its_own_value_and_nothing_else() {
        for kind in [TaskKind::Velocity, TaskKind::StandUp] {
            let used: Vec<&Field> = FIELDS.iter().filter(|f| f.applies_to(kind)).collect();
            for (i, f) in used.iter().enumerate() {
                let before = TaskCfg::empty(kind);
                let mut after = before.clone();
                let new: Vec<f64> = (0..f.shape.len()).map(|k| if f.shape == Shape::Bool { 1.0 } else { 3.0 + k as f64 }).collect();
                (f.set)(&mut after, &new);
                assert_eq!((f.get)(&after), new, "{}", f.path);
                for (j, g) in used.iter().enumerate() {
                    if i != j {
                        assert_eq!((g.get)(&after), (g.get)(&before), "{} also changes {}", f.path, g.path);
                    }
                }
            }
        }
        for (i, f) in FIELDS.iter().enumerate() {
            assert_eq!(field(f.path), Some(i), "{} is listed twice", f.path);
        }
    }

    /// The training log, the app and the files use the same names.
    #[test]
    fn every_reward_term_has_a_weight_in_the_file_and_the_other_way_round() {
        for (kind, terms) in [(TaskKind::Velocity, &TERM_NAMES_REAL[..]), (TaskKind::StandUp, &STANDUP_TERM_NAMES[..])] {
            let mut want: Vec<String> = terms.iter().map(|t| format!("rewards.{t}.weight")).collect();
            let mut got: Vec<String> =
                FIELDS.iter().filter(|f| f.applies_to(kind) && f.path.ends_with(".weight")).map(|f| f.path.to_string()).collect();
            want.sort();
            got.sort();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn a_printed_task_reads_back_the_same() {
        for n in builtin_names() {
            let t = TaskFile::builtin(n).unwrap();
            let back = from(&t.render()).unwrap_or_else(|e| panic!("{n}: {e}"));
            assert_eq!(fingerprint(&back), fingerprint(&t), "{n}");
            assert_eq!(back.stages(), t.stages(), "{n}");
            assert_eq!((back.name, back.title, back.iterations), (t.name, t.title, t.iterations));
            assert!(back.warnings.is_empty(), "{n}: {:?}", back.warnings);
        }
    }

    const MINE: &str = "schema = 1\nname = \"mine\"\nbase = \"velocity\"\n";

    #[test]
    fn a_value_set_in_a_file_stays_for_the_whole_training() {
        let t = from(&format!("{MINE}[rewards.action_rate]\nweight = -0.3\n")).unwrap();
        for step in [0, 12_000, 1_000_000] {
            let mut c = t.cfg.clone();
            apply_curriculum(&mut c, step);
            assert_eq!(c.w_action_rate, -0.3, "step {step}");
            // The rest of the base's stages are still there.
            assert_eq!(c.rel_standing, if step == 0 { 0.02 } else if step == 12_000 { 0.05 } else { 0.25 });
        }
        let t = from(&format!("{MINE}[curriculum]\n\"rewards.air_time.weight\" = [[0, 1], [10, 2.5]]\n")).unwrap();
        let at = |step| {
            let mut c = t.cfg.clone();
            apply_curriculum(&mut c, step);
            (c.w_air_time, c.w_action_rate)
        };
        assert_eq!((t.cfg.w_air_time, at(239), at(240)), (1.0, (1.0, -0.1), (2.5, -0.1)));
    }

    #[test]
    fn a_wrong_file_says_what_is_wrong() {
        let err = |rest: &str| from(&format!("{MINE}{rest}")).unwrap_err();
        assert!(err("[rewards.foot_slipp]\nweight = -1").contains("Did you mean rewards.foot_slip.weight?"));
        assert!(err("[rewards.gentle_rise]\nweight = 1").contains("does nothing in a walk task"));
        assert!(err("[commands]\nforward = [0.4, 0.1]").contains("from high to low"));
        assert!(err("[commands]\nslow_share = 2").contains("between 0 and 1"));
        assert!(err("[rewards.track_lin]\nstd = 0").contains("more than zero"));
        assert!(err("[sensors]\naction_delay = [3, 9]").contains("between 0 and 6"));
        assert!(err("[limits]\nreal_duck = 1").contains("true or false"));
        assert!(err("[episode]\nlength_s = nan").contains("a number of seconds"));
        assert!(err("[rewards.air_time]\nweight = 1\n[curriculum]\n\"rewards.air_time.weight\" = [[0, 1]]").contains("set twice"));
        assert!(err("[curriculum]\n\"rewards.air_time.weight\" = [[5, 1]]").contains("from iteration 0"));
        assert!(err("kind = \"get-up\"").contains("is a walk task"));
        assert!(from("schema = 2\nname = \"x\"\nbase = \"velocity\"").unwrap_err().contains("schema 2"));
        assert!(from("schema = 1\nname = \"x\"\nkind = \"walk\"").unwrap_err().contains("Missing: episode.length_s"));
        assert!(TaskFile::load("nope").unwrap_err().contains("unknown task"));
        // A sign that is probably a slip is allowed, with a note.
        let t = from(&format!("{MINE}[rewards.foot_slip]\nweight = 0.1\n")).unwrap();
        assert_eq!(t.warnings.len(), 1);
    }

    #[test]
    fn a_base_can_be_another_file_but_not_itself() {
        let d = std::env::temp_dir().join(format!("geas-task-files-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let put = |n: &str, t: &str| {
            std::fs::write(d.join(n), t).unwrap();
            d.join(n).to_string_lossy().into_owned()
        };
        put("a.toml", &format!("{MINE}[rewards.foot_slip]\nweight = -0.4\n"));
        let b = put("b.toml", "schema = 1\nname = \"b\"\nbase = \"a.toml\"\n[rewards.upright]\nweight = 1.0\n");
        let c = TaskFile::load(&b).unwrap().cfg;
        assert_eq!((c.w_foot_slip, c.w_upright, c.w_air_time), (-0.4, 1.0, 3.0));
        let own = put("c.toml", "schema = 1\nname = \"c\"\nbase = \"c.toml\"\n");
        assert!(TaskFile::load(&own).unwrap_err().contains("build on itself"));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
