// SPDX-License-Identifier: Apache-2.0
//! BAM M6 actuator models for the Feetech HD-1910 and the Dynamixel XL330, ported from Rhoban/bam
//! (`bam/feetech/actuator.py`, `bam/actuator.py`, `bam/mjlab.py` @ 62bd8ce, Apache 2.0)
//! plus the microduck-replica additions (friction_scale DR, goal-limiter seeding).
//!
//! Per joint, per physics substep:
//!   vin_eff  = max(vin - drop_gain * sum_j |prev_motor_torque_j|, vin_min)
//!   q_smooth = clamp(q_target, q_smooth - vmax*dt, q_smooth + vmax*dt)
//!   duty     = clamp((q_smooth - q) * kp * error_gain * error_gain_ratio, -max_pwm, max_pwm)
//!   torque   = kt * (vin_eff * duty) / R - kt^2 * (dq * kd_scale) / R
//! The friction budget goes into MuJoCo's dof_frictionloss (velocity-independent part)
//! and dof_damping (viscous), so MuJoCo's solver does the static-friction clipping.

use serde::Deserialize;

/// STS3215 controller constants used by BAM for the Feetech family.
pub const ERROR_GAIN: f64 = 0.166;
pub const MAX_PWM: f64 = 0.97;

fn one() -> f64 {
    1.0
}

#[derive(Clone, Debug, Deserialize)]
pub struct M6Params {
    pub kt: f64,
    #[serde(default = "one")]
    pub error_gain_ratio: f64,
    #[serde(rename = "R")]
    pub r: f64,
    pub armature: f64,
    pub friction_base: f64,
    pub friction_stribeck: f64,
    pub load_friction_motor: f64,
    pub load_friction_external: f64,
    pub load_friction_motor_stribeck: f64,
    pub load_friction_external_stribeck: f64,
    pub load_friction_motor_quad: f64,
    pub load_friction_external_quad: f64,
    pub dtheta_stribeck: f64,
    pub alpha: f64,
    pub friction_viscous: f64,
    #[serde(default)]
    pub max_velocity: f64,
}

impl M6Params {
    pub fn from_json_file(path: &str) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        serde_json::from_str(&s).map_err(|e| format!("{path}: {e}"))
    }
}

/// Firmware controller family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Controller {
    /// Feetech STS3215-style (HD-1910): goal limiter, error gain 0.166, max PWM 0.97.
    FeetechSts3215,
    /// Dynamixel XL330: P control with encoder/PWM scaling, 1.75 A current limiter, no goal limiter.
    DynamixelXl330,
}

/// XL330: (4096 counts / 2 pi) / (kp divisor 256 * PWM limit 885), from bam/dynamixel/actuator.py.
pub const XL330_ERROR_GAIN: f64 = (4096.0 / (2.0 * std::f64::consts::PI)) / (256.0 * 885.0);
pub const XL330_MAX_CURRENT: f64 = 1.75;

/// Training-time actuator settings (replica's FeetechBamActuatorCfg / FrictionDRBamActuatorCfg).
#[derive(Clone, Debug)]
pub struct BamCfg {
    pub controller: Controller,
    pub kp_fw: f64,
    pub vin_range: (f64, f64),
    pub vin_drop_gain_range: (f64, f64),
    pub vin_min: f64,
}

impl BamCfg {
    /// `Mjlab-Velocity-Flat-MicroDuck-HD1910`.
    pub fn hd1910() -> Self {
        Self {
            controller: Controller::FeetechSts3215,
            kp_fw: 5.0,
            vin_range: (7.4, 8.0),
            vin_drop_gain_range: (0.0, 0.2),
            vin_min: 7.0,
        }
    }
    /// `Mjlab-Velocity-Flat-MicroDuck` (Pollen XL330).
    pub fn xl330() -> Self {
        Self {
            controller: Controller::DynamixelXl330,
            kp_fw: 200.0,
            vin_range: (6.5, 8.2),
            vin_drop_gain_range: (0.0, 0.2),
            vin_min: 6.0,
        }
    }
    pub fn by_name(name: &str) -> Option<Self> {
        match name {
            "hd1910" => Some(Self::hd1910()),
            "xl330" => Some(Self::xl330()),
            _ => None,
        }
    }
}

impl Default for BamCfg {
    fn default() -> Self {
        Self::hd1910()
    }
}

impl BamCfg {
    /// MuJoCo motor forcerange, from the top of the voltage range (as bam.mjlab.edit_spec).
    pub fn force_limit(&self, p: &M6Params) -> f64 {
        self.vin_range.1 * p.kt / p.r
    }
}

/// Per-env actuator state.
#[derive(Clone, Debug)]
pub struct BamState {
    pub vin: f64,
    pub drop_gain: f64,
    pub kp_scale: f64,
    pub kd_scale: f64,
    pub friction_scale: f64,
    pub q_target_smooth: Vec<f64>,
    pub prev_motor_torque: Vec<f64>,
    pub goal_reset_pending: bool,
}

impl BamState {
    pub fn new(nj: usize, vin: f64, drop_gain: f64) -> Self {
        Self {
            vin,
            drop_gain,
            kp_scale: 1.0,
            kd_scale: 1.0,
            friction_scale: 1.0,
            q_target_smooth: vec![0.0; nj],
            prev_motor_torque: vec![0.0; nj],
            goal_reset_pending: true,
        }
    }
    /// Episode reset: vin and drop gain are startup-randomised and kept (as in bam.mjlab).
    pub fn reset(&mut self) {
        self.prev_motor_torque.iter_mut().for_each(|x| *x = 0.0);
        self.goal_reset_pending = true;
    }
}

#[inline]
pub fn effective_vin(cfg: &BamCfg, s: &BamState) -> f64 {
    let load: f64 = s.prev_motor_torque.iter().map(|t| t.abs()).sum();
    (s.vin - s.drop_gain * load).max(cfg.vin_min)
}

/// Firmware controller + DC motor equation for one joint.
/// Returns (motor torque, new q_target_smooth).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn motor_torque(
    p: &M6Params,
    ctl: Controller,
    kp: f64,
    vin: f64,
    q_target: f64,
    q_target_smooth: f64,
    q: f64,
    dq_scaled: f64,
    dt: f64,
) -> (f64, f64) {
    let (qs, duty) = match ctl {
        Controller::FeetechSts3215 => {
            let step = p.max_velocity * dt;
            let qs = q_target.clamp(q_target_smooth - step, q_target_smooth + step);
            (
                qs,
                ((qs - q) * kp * ERROR_GAIN * p.error_gain_ratio).clamp(-MAX_PWM, MAX_PWM),
            )
        }
        Controller::DynamixelXl330 => {
            let mut duty = (q_target - q) * kp * XL330_ERROR_GAIN;
            // Firmware current limiter as a duty window around the back-EMF duty.
            let span = p.r * XL330_MAX_CURRENT / vin;
            let center = p.kt * dq_scaled / vin;
            duty = duty.clamp(center - span, center + span);
            (q_target, duty.clamp(-1.0, 1.0))
        }
    };
    let volts = vin * duty;
    let torque = p.kt * volts / p.r - p.kt * p.kt * dq_scaled / p.r;
    (torque, qs)
}

/// Velocity-independent friction budget, m6 as implemented in bam.mjlab (mjlab variant).
#[inline]
pub fn friction_budget(p: &M6Params, motor: f64, external: f64, dq: f64) -> f64 {
    let stribeck = (-(dq.abs() / p.dtheta_stribeck).powf(p.alpha)).exp();
    let mut f = p.friction_base + stribeck * p.friction_stribeck;
    let gearbox = (external * p.load_friction_external - motor * p.load_friction_motor).abs();
    f += gearbox;
    let gearbox_s = (external * p.load_friction_external_stribeck
        - motor * p.load_friction_motor_stribeck)
        .abs();
    f += stribeck * gearbox_s;
    let (ae, am) = (external.abs(), motor.abs());
    let quad = if am > ae {
        p.load_friction_external_quad * ae * ae
    } else {
        p.load_friction_motor_quad * am * am
    };
    f + stribeck * quad
}

/// Full per-substep actuator update for all joints of one env.
/// `q`, `dq`: actuated joint positions/velocities. `external`: gearbox load (−bias + constraint −
/// own friction force). `prev_actuator`: qfrc_actuator of the previous solve.
/// Writes `torque_out` and `frictionloss_out`; returns the viscous damping coefficient.
#[allow(clippy::too_many_arguments)]
pub fn compute(
    p: &M6Params,
    cfg: &BamCfg,
    s: &mut BamState,
    q_target: &[f64],
    q: &[f64],
    dq: &[f64],
    external: &[f64],
    prev_actuator: &[f64],
    dt: f64,
    torque_out: &mut [f64],
    frictionloss_out: &mut [f64],
) -> f64 {
    if s.goal_reset_pending && cfg.controller == Controller::FeetechSts3215 {
        // Replica's FeetechBamActuator seeds the goal limiter from the MEASURED joint
        // position (cmd.pos) on the first compute after reset.
        s.q_target_smooth.copy_from_slice(q);
        s.goal_reset_pending = false;
    }
    let vin = effective_vin(cfg, s);
    let kp = cfg.kp_fw * s.kp_scale;
    for j in 0..q.len() {
        let (t, qs) = motor_torque(
            p,
            cfg.controller,
            kp,
            vin,
            q_target[j],
            s.q_target_smooth[j],
            q[j],
            dq[j] * s.kd_scale,
            dt,
        );
        s.q_target_smooth[j] = qs;
        torque_out[j] = t;
        frictionloss_out[j] =
            friction_budget(p, prev_actuator[j], external[j], dq[j]) * s.friction_scale;
    }
    s.prev_motor_torque.copy_from_slice(torque_out);
    p.friction_viscous
}
