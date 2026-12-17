// SPDX-License-Identifier: Apache-2.0
//! The BAM M6 servo model (bam.rs) as a Metal kernel run before the physics in every substep:
//! command delay ring with a per-world random lag, Feetech goal limiter or XL330 current limiter,
//! DC motor torque, velocity-independent friction budget and supply-voltage drop. One thread per
//! world. It reads q and dq from the physics state and the previous substep's loads from the
//! F_AUX export, and writes the actuator controls and the dofs' damping and friction loss.
//!
//! Per-world state (floats, see the S_* offsets): ring head, xorshift32 RNG state (bits), goal
//! reset pending, vin, drop gain, kp scale, kd scale, friction scale, goal-limiter targets [nj],
//! previous motor torques [nj], delay ring [(MAX_LAG + 1) x nj], this tick's targets [nj].

use crate::bam::{
    BamCfg, Controller, M6Params, ERROR_GAIN, MAX_PWM, XL330_ERROR_GAIN, XL330_MAX_CURRENT,
};
use crate::env::Layout;
use crate::task::TaskCfg;

pub const KERNEL: &str = "geas_servo";
pub const MAX_LAG: usize = 6;
pub const S_HEAD: usize = 0;
pub const S_RNG: usize = 1;
pub const S_PENDING: usize = 2;
pub const S_VIN: usize = 3;
pub const S_DROP: usize = 4;
pub const S_KP: usize = 5;
pub const S_KD: usize = 6;
pub const S_FSC: usize = 7;
pub const S_QS: usize = 8;

pub struct ServoLayout {
    pub nj: usize,
    pub prev: usize,
    pub ring: usize,
    pub target: usize,
    pub floats: usize,
}

impl ServoLayout {
    pub fn new(nj: usize) -> Self {
        let prev = S_QS + nj;
        let ring = prev + nj;
        let target = ring + (MAX_LAG + 1) * nj;
        Self {
            nj,
            prev,
            ring,
            target,
            floats: target + nj,
        }
    }
}

fn ints(v: &[usize]) -> String {
    v.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

fn f(x: f64) -> String {
    format!("{:.9e}f", x)
}

/// Metal source of the servo kernel for this env (joint layout, servo parameters, task timing).
/// `lag` overrides the task's command-delay range (checks use a fixed lag).
pub fn source(
    p: &M6Params,
    b: &BamCfg,
    lay: &Layout,
    cfg: &TaskCfg,
    nq: usize,
    nv: usize,
    nu: usize,
    aux_stride: usize,
    lag: Option<(usize, usize)>,
) -> String {
    let sl = ServoLayout::new(lay.nj);
    let (lo, hi) = lag.unwrap_or(cfg.act_delay_lag);
    let feetech = b.controller == Controller::FeetechSts3215;
    format!(
        r#"#include <metal_stdlib>
using namespace metal;
#define LANES 1
#define TGS 1
#define WPG 32
#define NJ {nj}
#define NQ {nq}
#define NV {nv}
#define NU {nu}
#define AUX_STRIDE {aux_stride}
#define MAX_LAG {max_lag}
#define LAG_LO {lo}u
#define LAG_HI {hi}u
#define FEETECH {feetech}
#define S_PREV {s_prev}
#define S_RING {s_ring}
#define S_TGT {s_tgt}
#define S_N {s_n}
constant int QADR[NJ] = {{ {qadr} }};
constant int DADR[NJ] = {{ {dadr} }};
constant int ACT[NJ] = {{ {act} }};
constant float KT = {kt}, RR = {r}, EG_RATIO = {egr}, VMAX = {vmax}, DT = {dt};
constant float FR_BASE = {fb}, FR_STRIB = {fs}, LF_M = {lfm}, LF_E = {lfe}, LF_MS = {lfms}, LF_ES = {lfes};
constant float LF_MQ = {lfmq}, LF_EQ = {lfeq}, DTH_S = {dths}, ALPHA = {alpha}, F_VISC = {fvisc};
constant float KP_FW = {kpfw}, VIN_MIN = {vinmin}, ERROR_GAIN = {eg}, MAX_PWM = {maxpwm};
constant float XL_GAIN = {xlg}, XL_IMAX = {xli};

// Velocity-independent friction budget (bam.rs friction_budget).
inline float friction_budget(float motor, float external, float dq) {{
    float stribeck = exp(-pow(fabs(dq) / DTH_S, ALPHA));
    float fr = FR_BASE + stribeck * FR_STRIB;
    fr += fabs(external * LF_E - motor * LF_M);
    fr += stribeck * fabs(external * LF_ES - motor * LF_MS);
    float ae = fabs(external), am = fabs(motor);
    float quad = am > ae ? LF_EQ * ae * ae : LF_MQ * am * am;
    return fr + stribeck * quad;
}}

kernel void geas_servo(device float* qpos_io [[buffer(0)]],
                       device float* qvel_io [[buffer(1)]],
                       device float* ctrl [[buffer(2)]],
                       device float* dofp [[buffer(3)]],
                       device const float* pairf [[buffer(4)]],
                       device float* qacc_ws [[buffer(5)]],
                       device float* efc [[buffer(6)]],
                       device float* sol [[buffer(7)]],
                       device float* out [[buffer(8)]],
                       device const int* MI [[buffer(9)]],
                       device const float* MF [[buffer(10)]],
                       device float* sv [[buffer(11)]],
                       constant uint& nworld [[buffer(12)]],
                       uint w [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_threadgroup]])
{{
    (void)pairf; (void)qacc_ws; (void)efc; (void)out; (void)MI; (void)MF; (void)lane;
    if (w >= nworld) return;
    device float* s = sv + w * S_N;
    // Command delay: push this substep's targets, read a lagged slot (lag LAG_LO..LAG_HI substeps).
    uint head = ((uint)s[0] + 1u) % (MAX_LAG + 1);
    for (int j = 0; j < NJ; j++) s[S_RING + head * NJ + j] = s[S_TGT + j];
    uint rs = as_type<uint>(s[1]);
    rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5;
    uint lag = LAG_LO + rs % (LAG_HI - LAG_LO + 1u);
    uint slot = (head + MAX_LAG + 1 - lag) % (MAX_LAG + 1);
    s[0] = (float)head;
    s[1] = as_type<float>(rs);
    float q[NJ], dq[NJ];
    for (int j = 0; j < NJ; j++) {{ q[j] = qpos_io[w * NQ + QADR[j]]; dq[j] = qvel_io[w * NV + DADR[j]]; }}
#if FEETECH
    if (s[2] != 0.0f) {{
        // Goal limiter seeded from the measured position on the first compute after a reset.
        for (int j = 0; j < NJ; j++) s[8 + j] = q[j];
        s[2] = 0.0f;
    }}
#endif
    float load = 0;
    for (int j = 0; j < NJ; j++) load += fabs(s[S_PREV + j]);
    float vin = max(s[3] - s[4] * load, VIN_MIN);
    float kp = KP_FW * s[5], kd = s[6], fsc = s[7];
    device const float* aux = sol + w * AUX_STRIDE;
    float tq[NJ];
    for (int j = 0; j < NJ; j++) {{
        int d = DADR[j];
        float qt = s[S_RING + slot * NJ + j];
        float dqs = dq[j] * kd;
#if FEETECH
        float step = VMAX * DT;
        float qs = clamp(qt, s[8 + j] - step, s[8 + j] + step);
        float duty = clamp((qs - q[j]) * kp * ERROR_GAIN * EG_RATIO, -MAX_PWM, MAX_PWM);
        s[8 + j] = qs;
#else
        float duty = (qt - q[j]) * kp * XL_GAIN;
        float span = RR * XL_IMAX / vin, center = KT * dqs / vin;
        duty = clamp(clamp(duty, center - span, center + span), -1.0f, 1.0f);
        s[8 + j] = qt;
#endif
        float torque = KT * (vin * duty) / RR - KT * KT * dqs / RR;
        tq[j] = torque;
        float external = -aux[d] + aux[2 * NV + d];
        float fl = friction_budget(aux[NV + d], external, dq[j]) * fsc;
        ctrl[w * NU + ACT[j]] = torque;
        dofp[w * 3 * NV + d] = F_VISC;
        dofp[w * 3 * NV + 2 * NV + d] = fl;
    }}
    for (int j = 0; j < NJ; j++) s[S_PREV + j] = tq[j];
}}
"#,
        nj = lay.nj,
        nq = nq,
        nv = nv,
        nu = nu,
        aux_stride = aux_stride,
        max_lag = MAX_LAG,
        lo = lo,
        hi = hi,
        feetech = feetech as u8,
        s_prev = sl.prev,
        s_ring = sl.ring,
        s_tgt = sl.target,
        s_n = sl.floats,
        qadr = ints(&lay.qadr),
        dadr = ints(&lay.dadr),
        act = ints(&lay.act_of_joint),
        kt = f(p.kt),
        r = f(p.r),
        egr = f(p.error_gain_ratio),
        vmax = f(p.max_velocity),
        dt = f(cfg.timestep),
        fb = f(p.friction_base),
        fs = f(p.friction_stribeck),
        lfm = f(p.load_friction_motor),
        lfe = f(p.load_friction_external),
        lfms = f(p.load_friction_motor_stribeck),
        lfes = f(p.load_friction_external_stribeck),
        lfmq = f(p.load_friction_motor_quad),
        lfeq = f(p.load_friction_external_quad),
        dths = f(p.dtheta_stribeck),
        alpha = f(p.alpha),
        fvisc = f(p.friction_viscous),
        kpfw = f(b.kp_fw),
        vinmin = f(b.vin_min),
        eg = f(ERROR_GAIN),
        maxpwm = f(MAX_PWM),
        xlg = f(XL330_ERROR_GAIN),
        xli = f(XL330_MAX_CURRENT),
    )
}
