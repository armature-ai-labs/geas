// SPDX-License-Identifier: Apache-2.0
// Ports the microDuck tasks from microduck-replica's mjlab configuration (software/training,
// Apache-2.0, by the microduck-replica authors). See NOTICE.
//! Batched CPU env for the microDuck HD-1910 velocity task.
//!
//! Layout: one base MjModel; the envs are split into chunks and each chunk owns a private copy
//! of the model. Per-env model parameters (BAM friction budget, randomised armature, CoM, mass,
//! foot friction) are written into the chunk's model just before that env steps, so every env
//! gets its own parameters without one model per env. Chunks run in parallel on rayon.

use std::ffi::CString;

use mujoco_rs::mujoco_c::*;
use rayon::prelude::*;

use crate::bam::{self, BamCfg, BamState, M6Params};
use crate::math::*;
use crate::task::{self, TaskCfg, TaskKind};

const MAX_LAG: usize = 6;
pub const STANDUP_TERM_NAMES: [&str; 23] = [
    "pose_stand_legs",
    "head_pose_tracking",
    "head_pose_bias",
    "pose_stand_l1",
    "height_stand",
    "height_stand_sharp",
    "height_stand_l1",
    "com_upward_velocity",
    "gentle_rise",
    "arrival_damping",
    "upright_linear",
    "upright_sharp",
    "standing_composite",
    "body_pose_tracking",
    "action_rate_l2",
    "joint_torque_rate_l2",
    "body_ang_vel",
    "angular_momentum",
    "self_collisions",
    "dof_pos_limits",
    "roll_to_side",
    "tuck_to_kneel",
    "joint_speed_limit",
];
pub const TERM_NAMES: [&str; 14] = [
    "track_lin",
    "track_ang",
    "upright",
    "pose",
    "body_ang_vel",
    "angmom",
    "dof_pos_limits",
    "action_rate",
    "air_time",
    "foot_clearance",
    "foot_swing",
    "foot_slip",
    "self_collision",
    "head_pose",
];
/// `velocity-real`: the same, then the two sharper tracking terms.
pub const TERM_NAMES_REAL: [&str; 16] = {
    let mut names = ["slow_track_lin"; 16];
    let mut i = 0;
    while i < TERM_NAMES.len() {
        names[i] = TERM_NAMES[i];
        i += 1;
    }
    names[15] = "slow_track_ang";
    names
};
const FRICTION_DOF: i32 = 1; // mjCNSTR_FRICTION_DOF
const SOLREF_FRICTION: [f64; 2] = [-5.0e4, -2.0e2];
const SOLIMP_FRICTION: [f64; 5] = [0.99, 0.9999, 0.001, 0.5, 2.0];

struct ModelPtr(*mut mjModel);
unsafe impl Send for ModelPtr {}
unsafe impl Sync for ModelPtr {}
impl Drop for ModelPtr {
    fn drop(&mut self) {
        unsafe { mj_deleteModel(self.0) }
    }
}
struct DataPtr(*mut mjData);
unsafe impl Send for DataPtr {}
impl Drop for DataPtr {
    fn drop(&mut self) {
        unsafe { mj_deleteData(self.0) }
    }
}

#[inline]
unsafe fn sl<'a, T>(p: *mut T, n: usize) -> &'a mut [T] {
    std::slice::from_raw_parts_mut(p, n)
}

fn name_of(m: &mjModel, adr: i32) -> String {
    unsafe {
        std::ffi::CStr::from_ptr(m.names.add(adr as usize))
            .to_string_lossy()
            .into_owned()
    }
}

fn id_of(m: *const mjModel, ty: mjtObj, name: &str) -> i32 {
    let c = CString::new(name).unwrap();
    unsafe { mj_name2id(m, ty as i32, c.as_ptr()) }
}

/// Indices resolved once from the model.
#[derive(Clone, Debug)]
pub struct Layout {
    pub nj: usize,
    pub joint_names: Vec<String>,
    pub qadr: Vec<usize>,
    pub dadr: Vec<usize>,
    pub act_of_joint: Vec<usize>,
    pub default_pos: Vec<f64>,
    pub soft_lo: Vec<f64>,
    pub soft_hi: Vec<f64>,
    /// Joint targets are held inside these; infinite unless `TaskCfg::real_limits`.
    pub target_lo: Vec<f64>,
    pub target_hi: Vec<f64>,
    pub leg_mask: Vec<bool>,
    pub std_stand: Vec<f64>,
    pub std_walk: Vec<f64>,
    pub head_idx: [usize; 4],
    pub root_body: usize,
    pub head_bodies: Vec<usize>,
    pub feet_sites: [usize; 2],
    pub feet_geoms: [usize; 2],
    pub floor_geom: usize,
    pub orig_body_ipos: Vec<[f64; 3]>, // root + head bodies
    pub orig_root_mass: f64,
    pub orig_root_inertia: [f64; 3],
    /// Leg joints (everything except the 4 neck/head joints).
    pub legs: Vec<usize>,
    /// Sitting keyframe joint targets (HOME with SITTING_OVERRIDES).
    pub sit_pose: Vec<f64>,
}

#[derive(Clone)]
struct EnvState {
    data_idx: usize,
    rng: Rng,
    bam: BamState,
    ticks: u32,
    // commands
    twist: [f64; 3],
    head_cmd: [f64; 4],
    body_cmd: [f64; 6],
    t_twist: f64,
    t_head: f64,
    t_body: f64,
    t_push: f64,
    // actions + actuator delay ring
    action: Vec<f64>,
    prev_action: Vec<f64>,
    /// Previous shaping potentials (side, tuck) for standup-roll2; NaN right after a reset.
    prev_phi: [f64; 2],
    delay: Vec<f64>, // (MAX_LAG+1) x nj ring of joint targets
    delay_head: usize,
    // observation state
    encoder_bias: Vec<f64>,
    imu_q: Q,
    imu_lag: [usize; 2],
    imu_lag_timer: [u32; 2],
    prev_ang_vel: V3,
    prev_grav: V3,
    prev_joint_vel: Vec<f64>,
    // contact sensor state
    air_time: [f64; 2],
    contact_time: [f64; 2],
    peak_height: [f64; 2],
    // per-env model overlay
    frictionloss: Vec<f64>,
    armature: Vec<f64>,
    base_com_startup: V3,
    body_ipos: Vec<[f64; 3]>,
    root_mass: f64,
    root_inertia: [f64; 3],
    foot_friction: f64,
    // contact cache for the critic
    foot_found: [bool; 2],
    foot_h: [f64; 2],
    foot_force: [[f64; 3]; 2],
    // stand-up reward state
    prev_vz: f64,
    prev_force: Vec<f64>,
    have_prev_force: bool,
    head_bias_ema: [f64; 4],
    /// Commanded minus real speed (forward, sideways, turn), averaged over `slow_track_tau`.
    slow_err: V3,
    critic_foot_h: bool,
    // stats
    ep_return: f64,
    pub term_sums: [f64; NTERMS],
}

const NTERMS: usize = 24;

struct Chunk {
    model: ModelPtr,
    datas: Vec<DataPtr>,
    envs: Vec<EnvState>,
}

pub struct BatchEnv {
    pub cfg: TaskCfg,
    pub bam_cfg: BamCfg,
    pub params: M6Params,
    pub layout: Layout,
    pub num_envs: usize,
    pub obs_dim: usize,
    base: ModelPtr,
    chunks: Vec<Chunk>,
    pub obs: Vec<f32>,
    pub critic_dim: usize,
    pub critic: Vec<f32>,
    pub rew: Vec<f32>,
    pub done: Vec<u8>,
    pub timeout: Vec<u8>,
    pub finished_returns: Vec<f64>,
    /// Global tick counter (mjlab common_step_counter), drives the curriculum.
    pub common_step: u64,
    pub curriculum: bool,
    /// Body mass / inertia / CoM randomisation off (`disable_body_dr`), kept through the curriculum.
    pub body_dr_off: bool,
    /// Geas GPU physics backend (`enable_gpu`).
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    pub(crate) gpu: Option<gpu_backend::GpuBackend>,
}

/// Replica curriculum (stages in env ticks), minus head_pose_bias which is not ported yet.
fn stage<T: Copy>(step: u64, stages: &[(u64, T)]) -> T {
    let mut v = stages[0].1;
    for &(s, x) in stages {
        if step >= s {
            v = x;
        }
    }
    v
}

fn apply_curriculum(cfg: &mut TaskCfg, step: u64) {
    if cfg.kind == TaskKind::StandUp {
        return apply_standup_curriculum(cfg, step);
    }
    cfg.w_action_rate = stage(
        step,
        &[
            (0, -0.1),
            (12000, -0.2),
            (18000, -0.4),
            (24000, -0.6),
            (30000, -0.8),
            (36000, -1.0),
        ],
    );
    cfg.rel_standing = stage(
        step,
        &[
            (0, 0.02),
            (12000, 0.05),
            (18000, 0.1),
            (24000, 0.15),
            (36000, 0.2),
            (48000, 0.25),
        ],
    );
    cfg.head_ranges = stage(
        step,
        &[
            (
                0,
                [(-0.05, 0.05), (-0.05, 0.05), (-0.07, 0.07), (-0.015, 0.015)],
            ),
            (
                12000,
                [(-0.17, 0.17), (-0.17, 0.17), (-0.21, 0.21), (-0.047, 0.047)],
            ),
            (
                24000,
                [(-0.39, 0.39), (-0.39, 0.39), (-0.49, 0.49), (-0.11, 0.11)],
            ),
            (
                36000,
                [(-0.72, 0.72), (-0.72, 0.72), (-0.91, 0.91), (-0.2, 0.2)],
            ),
            (
                48000,
                [(-1.1, 1.1), (-1.1, 1.1), (-1.4, 1.4), (-0.31, 0.31)],
            ),
        ],
    );
    cfg.com_reset = stage(
        step,
        &[(0, 0.003), (12000, 0.005), (24000, 0.01), (36000, 0.015)],
    );
    cfg.head_com_reset = stage(step, &[(0, 0.003), (12000, 0.005), (24000, 0.01)]);
}

/// Stand-up curriculum (replica microduck_standup_env_cfg.py), stages in env ticks (iteration x 24).
fn apply_standup_curriculum(cfg: &mut TaskCfg, step: u64) {
    const I: u64 = 24;
    let deg = |x: f64| x.to_radians();
    cfg.su.ground_mix = stage(
        step,
        &[
            (0, [0.20, 0.00, 0.40, 0.40]),
            (600 * I, [0.35, 0.10, 0.30, 0.25]),
            (1500 * I, [0.30, 0.25, 0.25, 0.20]),
            (2500 * I, [0.30, 0.35, 0.20, 0.15]),
        ],
    );
    cfg.head_ranges = stage(
        step,
        &[
            (
                0,
                [(-0.05, 0.05), (-0.05, 0.05), (-0.07, 0.07), (-0.015, 0.015)],
            ),
            (
                500 * I,
                [(-0.17, 0.17), (-0.17, 0.17), (-0.21, 0.21), (-0.047, 0.047)],
            ),
            (
                1000 * I,
                [(-0.39, 0.39), (-0.39, 0.39), (-0.49, 0.49), (-0.11, 0.11)],
            ),
            (
                1500 * I,
                [(-0.72, 0.72), (-0.72, 0.72), (-0.91, 0.91), (-0.2, 0.2)],
            ),
            (
                2000 * I,
                [(-1.1, 1.1), (-1.1, 1.1), (-1.4, 1.4), (-0.31, 0.31)],
            ),
        ],
    );
    cfg.com_reset = stage(
        step,
        &[
            (0, 0.003),
            (500 * I, 0.005),
            (1000 * I, 0.01),
            (1500 * I, 0.015),
        ],
    );
    cfg.head_com_reset = stage(step, &[(0, 0.003), (500 * I, 0.005), (1000 * I, 0.01)]);
    cfg.push_vel = stage(step, &[(0, 0.0), (500 * I, 0.08), (1000 * I, 0.3)]);
    cfg.w_action_rate = stage(
        step,
        &[
            (0, -0.1),
            (500 * I, -0.2),
            (750 * I, -0.4),
            (1000 * I, -0.6),
            (1250 * I, -0.8),
            (1500 * I, -1.0),
        ],
    );
    let su = &mut cfg.su;
    su.w_arrival = stage(step, &[(0, 0.0), (3000 * I, -0.025), (4000 * I, -0.05)]);
    su.w_head_bias = stage(step, &[(0, 0.0), (3000 * I, 0.5), (4000 * I, 1.5)]);
    su.w_torque_rate = stage(step, &[(0, 0.0), (3000 * I, -1e-3)]);
    su.w_body_track = stage(
        step,
        &[(0, 0.0), (2500 * I, 1.5), (3000 * I, 3.0), (4000 * I, 4.0)],
    );
    su.w_height_sharp = stage(step, &[(0, 1.0), (3000 * I, 0.5), (4000 * I, 0.2)]);
    su.w_upright_sharp = stage(step, &[(0, 1.5), (3000 * I, 1.0), (4000 * I, 0.5)]);
    su.w_composite = stage(step, &[(0, 3.75), (3000 * I, 2.5), (4000 * I, 1.5)]);
    let (xy, a0) = ((-0.005, 0.005), (-0.05, 0.05));
    cfg.body_ranges = stage(
        step,
        &[
            (0, [xy, xy, (-0.005, 0.005), a0, a0, a0]),
            (
                2500 * I,
                [
                    xy,
                    xy,
                    (-0.010, 0.005),
                    (-deg(8.0), deg(8.0)),
                    (-deg(8.0), deg(8.0)),
                    a0,
                ],
            ),
            (
                3000 * I,
                [
                    xy,
                    xy,
                    (-0.018, 0.008),
                    (-deg(12.0), deg(12.0)),
                    (-deg(12.0), deg(12.0)),
                    a0,
                ],
            ),
            (
                4000 * I,
                [
                    xy,
                    xy,
                    (-0.04, 0.03),
                    (-deg(15.0), deg(15.0)),
                    (-deg(15.0), deg(15.0)),
                    a0,
                ],
            ),
        ],
    );
}

impl BatchEnv {
    pub fn new(
        scene_xml: &str,
        params: M6Params,
        num_envs: usize,
        num_chunks: usize,
        cfg: TaskCfg,
        bam_cfg: BamCfg,
        seed: u64,
    ) -> Result<Self, String> {
        let base = load_and_prepare(scene_xml, &params, &bam_cfg, &cfg)?;
        let layout = resolve_layout(unsafe { &*base.0 }, &cfg)?;
        let nj = layout.nj;
        let obs_dim = task::actor_obs_dim(nj);
        let critic_dim = cfg.critic_dim(nj);
        let nchunks = num_chunks.clamp(1, num_envs.max(1));
        let mut chunks = Vec::with_capacity(nchunks);
        let mut env_id = 0usize;
        for c in 0..nchunks {
            let count = num_envs / nchunks + usize::from(c < num_envs % nchunks);
            let model = ModelPtr(unsafe { mj_copyModel(std::ptr::null_mut(), base.0) });
            let mut datas = Vec::with_capacity(count);
            let mut envs = Vec::with_capacity(count);
            for k in 0..count {
                datas.push(DataPtr(unsafe { mj_makeData(model.0) }));
                let mut rng = Rng::seeded(seed ^ ((env_id as u64 + 1) << 20));
                let e = new_env_state(k, &mut rng, &layout, &cfg, &bam_cfg, &params);
                envs.push(EnvState { rng, ..e });
                env_id += 1;
            }
            chunks.push(Chunk { model, datas, envs });
        }
        let mut s = Self {
            cfg,
            bam_cfg,
            params,
            layout,
            num_envs,
            obs_dim,
            base,
            chunks,
            obs: vec![0.0; num_envs * obs_dim],
            critic_dim,
            critic: vec![0.0; num_envs * critic_dim],
            rew: vec![0.0; num_envs],
            done: vec![0; num_envs],
            timeout: vec![0; num_envs],
            finished_returns: Vec::new(),
            common_step: 0,
            curriculum: true,
            body_dr_off: false,
            #[cfg(all(feature = "gpu", target_os = "macos"))]
            gpu: None,
        };
        s.reset_all();
        Ok(s)
    }

    pub fn reset_all(&mut self) {
        let (cfg, bcfg, p, lay, od) = (
            &self.cfg,
            &self.bam_cfg,
            &self.params,
            &self.layout,
            self.obs_dim,
        );
        let cd = self.critic_dim;
        let mut obs_rest = &mut self.obs[..];
        let mut cri_rest = &mut self.critic[..];
        for ch in self.chunks.iter_mut() {
            let n = ch.envs.len();
            let (o, rest) = obs_rest.split_at_mut(n * od);
            obs_rest = rest;
            let (c, crest) = cri_rest.split_at_mut(n * cd);
            cri_rest = crest;
            for (k, e) in ch.envs.iter_mut().enumerate() {
                let d = ch.datas[e.data_idx].0;
                reset_env(ch.model.0, d, e, lay, cfg, bcfg, p);
                write_critic(&mut c[k * cd..(k + 1) * cd], ch.model.0, d, e, lay);
                write_obs(&mut o[k * od..(k + 1) * od], d, e, lay, cfg, true);
            }
        }
        #[cfg(all(feature = "gpu", target_os = "macos"))]
        self.gpu_upload_all();
    }

    /// Fix the command delay at `lag` substeps instead of the task's random range. For paired
    /// checks; call before `enable_gpu` (the GPU servo kernel is built with the delay).
    pub fn set_fixed_act_delay(&mut self, lag: usize) {
        self.cfg.act_delay_lag = (lag, lag);
    }

    /// Command every env: walking speeds and head pose (from home), with no body pose. Held until the
    /// next call: the task's own random commands are off from here to the next reset.
    pub fn set_command(&mut self, twist: [f64; 3], head: [f64; 4]) {
        for e in self.chunks.iter_mut().flat_map(|ch| ch.envs.iter_mut()) {
            (e.twist, e.head_cmd, e.body_cmd) = (twist, head, [0.0; 6]);
            (e.t_twist, e.t_head, e.t_body) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
        }
    }

    /// `set_command` with its own command for every env: 7 numbers each, 3 speeds then 4 head angles.
    pub fn set_commands(&mut self, all: &[f64]) {
        assert_eq!(all.len(), 7 * self.num_envs);
        for (e, c) in self.chunks.iter_mut().flat_map(|ch| ch.envs.iter_mut()).zip(all.chunks_exact(7)) {
            (e.twist, e.head_cmd, e.body_cmd) = ([c[0], c[1], c[2]], [c[3], c[4], c[5], c[6]], [0.0; 6]);
            (e.t_twist, e.t_head, e.t_body) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
        }
    }

    /// Re-seed every env's random stream as `new` did, and reset every env. Two envs built
    /// alike and re-seeded alike start from the same states and draw the same commands, pushes
    /// and observation noise (with a fixed command delay), whichever physics steps them.
    /// `nudge` is added to every env's first velocity after the reset (0 for none): a control
    /// that shows how far runs drift apart from a tiny difference alone.
    pub fn reseed(&mut self, seed: u64, nudge: f64) {
        let mut env_id = 0u64;
        for ch in self.chunks.iter_mut() {
            for e in ch.envs.iter_mut() {
                e.rng = Rng::seeded(seed ^ ((env_id + 1) << 20));
                env_id += 1;
            }
        }
        self.reset_all();
        if nudge != 0.0 {
            for ch in self.chunks.iter_mut() {
                for e in ch.envs.iter() {
                    unsafe { *(*ch.datas[e.data_idx].0).qvel += nudge };
                }
            }
            #[cfg(all(feature = "gpu", target_os = "macos"))]
            self.gpu_upload_all();
        }
    }

    /// One control tick for every env: actions (num_envs x nj, raw policy output) in;
    /// obs, rew, done, timeout out. Done envs are reset and their obs is the new episode's.
    pub fn step(&mut self, actions: &[f32]) {
        let nj = self.layout.nj;
        let od = self.obs_dim;
        assert_eq!(actions.len(), self.num_envs * nj);
        #[cfg(all(feature = "gpu", target_os = "macos"))]
        if self.gpu.is_some() {
            return self.step_gpu(actions);
        }
        self.common_step += 1;
        if self.curriculum {
            apply_curriculum(&mut self.cfg, self.common_step);
            self.keep_body_dr_off();
        }
        let (cfg, bcfg, p, lay) = (&self.cfg, &self.bam_cfg, &self.params, &self.layout);

        // Split the flat buffers per chunk so chunks can run in parallel.
        let cd = self.critic_dim;
        let mut jobs = Vec::with_capacity(self.chunks.len());
        let mut cr = &mut self.critic[..];
        let (mut o, mut r, mut dn, mut to, mut a) = (
            &mut self.obs[..],
            &mut self.rew[..],
            &mut self.done[..],
            &mut self.timeout[..],
            actions,
        );
        for ch in self.chunks.iter_mut() {
            let n = ch.envs.len();
            let (o1, o2) = o.split_at_mut(n * od);
            let (r1, r2) = r.split_at_mut(n);
            let (d1, d2) = dn.split_at_mut(n);
            let (t1, t2) = to.split_at_mut(n);
            let (a1, a2) = a.split_at(n * nj);
            let (c1, c2) = cr.split_at_mut(n * cd);
            jobs.push((ch, o1, r1, d1, t1, a1, c1));
            cr = c2;
            o = o2;
            r = r2;
            dn = d2;
            to = t2;
            a = a2;
        }
        let finished: Vec<Vec<f64>> = jobs
            .into_par_iter()
            .map(|(ch, o, r, d, t, a, c)| {
                let mut fin = Vec::new();
                let m = ch.model.0;
                for (k, e) in ch.envs.iter_mut().enumerate() {
                    let data = ch.datas[e.data_idx].0;
                    let (rew, done, tout) =
                        step_env(m, data, e, &a[k * nj..(k + 1) * nj], lay, cfg, bcfg, p);
                    r[k] = rew as f32;
                    d[k] = done as u8;
                    t[k] = tout as u8;
                    if done {
                        fin.push(e.ep_return);
                        reset_env(m, data, e, lay, cfg, bcfg, p);
                    }
                    write_critic(&mut c[k * cd..(k + 1) * cd], m, data, e, lay);
                    write_obs(&mut o[k * od..(k + 1) * od], data, e, lay, cfg, done);
                }
                fin
            })
            .collect();
        for f in finished {
            self.finished_returns.extend(f);
        }
    }

    /// Mean per-tick value of each weighted reward term (before the dt factor), all envs.
    pub fn take_term_means(&mut self, ticks: u64) -> Vec<(&'static str, f64)> {
        let mut acc = [0.0f64; NTERMS];
        for ch in self.chunks.iter_mut() {
            for e in ch.envs.iter_mut() {
                for i in 0..NTERMS {
                    acc[i] += e.term_sums[i];
                    e.term_sums[i] = 0.0;
                }
            }
        }
        let denom = (ticks as f64 * self.num_envs as f64).max(1.0);
        self.term_names()
            .iter()
            .enumerate()
            .map(|(i, n)| (*n, acc[i] / denom))
            .collect()
    }

    pub fn term_names(&self) -> &'static [&'static str] {
        match self.cfg.kind {
            TaskKind::Velocity if self.cfg.w_slow_lin != 0.0 || self.cfg.w_slow_ang != 0.0 => &TERM_NAMES_REAL,
            TaskKind::Velocity => &TERM_NAMES,
            TaskKind::StandUp => &STANDUP_TERM_NAMES,
        }
    }

    /// Set the elapsed-ticks counter per env (rsl_rl's init_at_random_ep_len).
    pub fn set_episode_ticks(&mut self, ticks: &[u32]) {
        let mut i = 0;
        for ch in self.chunks.iter_mut() {
            for e in ch.envs.iter_mut() {
                e.ticks = ticks[i].min(self.cfg.episode_ticks - 1);
                i += 1;
            }
        }
    }

    pub fn episode_ticks(&self) -> Vec<u32> {
        self.chunks
            .iter()
            .flat_map(|c| c.envs.iter().map(|e| e.ticks))
            .collect()
    }

    /// Move the curriculum to `step` (env ticks) and keep it running from there (for resumed training).
    pub fn set_common_step(&mut self, step: u64) {
        self.common_step = step;
        if self.curriculum {
            apply_curriculum(&mut self.cfg, step);
            self.keep_body_dr_off();
        }
    }

    /// Jump the curriculum to `step` (env ticks) and freeze it there (for evaluation).
    pub fn freeze_curriculum_at(&mut self, step: u64) {
        self.common_step = step;
        apply_curriculum(&mut self.cfg, step);
        self.keep_body_dr_off();
        self.curriculum = false;
    }

    /// Stand-up reset mix: face down, face up, sitting, standing.
    pub fn set_ground_mix(&mut self, mix: [f64; 4]) {
        self.cfg.su.ground_mix = mix;
    }

    /// Per env: trunk height (m) and tilt from vertical (deg), current state.
    pub fn root_z_tilt(&self, out: &mut [f64]) {
        let mut i = 0;
        for ch in &self.chunks {
            for e in &ch.envs {
                let d = ch.datas[e.data_idx].0;
                let q = unsafe { std::slice::from_raw_parts((*d).qpos, 7) };
                out[2 * i] = q[2];
                out[2 * i + 1] = (1.0 - 2.0 * (q[4] * q[4] + q[5] * q[5]))
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees();
                i += 1;
            }
        }
    }

    /// Copy env `index`'s full qpos (model nq values) into `out`. For replays and debugging.
    pub fn env_qpos(&self, index: usize, out: &mut [f64]) -> bool {
        let mut i = 0;
        for ch in &self.chunks {
            for e in &ch.envs {
                if i == index {
                    let d = ch.datas[e.data_idx].0;
                    let nq = unsafe { (*self.base.0).nq as usize };
                    let q = unsafe { std::slice::from_raw_parts((*d).qpos, nq) };
                    out[..nq].copy_from_slice(q);
                    return true;
                }
                i += 1;
            }
        }
        false
    }

    /// Turn off body mass / inertia / CoM randomisation (for like-for-like CPU vs GPU runs) and reset.
    pub fn disable_body_dr(&mut self) {
        self.body_dr_off = true;
        self.keep_body_dr_off();
        let lay = &self.layout;
        for ch in self.chunks.iter_mut() {
            for e in ch.envs.iter_mut() {
                e.base_com_startup = [0.0; 3];
                e.body_ipos = lay.orig_body_ipos.clone();
                e.root_mass = lay.orig_root_mass;
                e.root_inertia = lay.orig_root_inertia;
            }
        }
        self.reset_all();
    }

    fn keep_body_dr_off(&mut self) {
        if self.body_dr_off {
            self.cfg.base_com_startup = [0.0; 3];
            self.cfg.com_reset = 0.0;
            self.cfg.head_com_reset = 0.0;
            self.cfg.mass_inertia_alpha = (0.0, 0.0);
        }
    }

    pub fn nq(&self) -> usize {
        unsafe { (*self.base.0).nq as usize }
    }

    pub fn base_model_ptr(&self) -> *const mjModel {
        self.base.0
    }
}

// ───────────────────────────── model preparation ─────────────────────────────

fn load_and_prepare(
    xml: &str,
    p: &M6Params,
    bcfg: &BamCfg,
    cfg: &TaskCfg,
) -> Result<ModelPtr, String> {
    let path = CString::new(xml).unwrap();
    let mut err = [0i8; 1000];
    let m = unsafe { mj_loadXML(path.as_ptr(), std::ptr::null(), err.as_mut_ptr(), 1000) };
    if m.is_null() {
        let msg = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        return Err(format!("load {xml}: {msg}"));
    }
    let mm = unsafe { &mut *m };
    // mjlab sim options for this task.
    mm.opt.timestep = cfg.timestep;
    mm.opt.integrator = mjtIntegrator::mjINT_IMPLICITFAST as i32;
    mm.opt.cone = 0; // pyramidal
    mm.opt.impratio = 1.0;
    mm.opt.iterations = 10;
    mm.opt.ls_iterations = 20;
    mm.opt.tolerance = 1e-8;
    mm.opt.ls_tolerance = 0.01;
    mm.opt.ccd_iterations = 50;

    // FULL_COLLISION: robot *_collision geoms collide (feet condim 3, priority 1, friction 1.0),
    // all other robot geoms are disabled.
    let ngeom = mm.ngeom as usize;
    unsafe {
        for g in 0..ngeom {
            let body = *mm.geom_bodyid.add(g);
            if body == 0 {
                continue;
            }
            let name = name_of(mm, *mm.name_geomadr.add(g));
            if name.is_empty() {
                // mjlab's CollisionCfg only touches geoms by name: unnamed geoms keep their XML
                // contype/conaffinity (walk model: self_collision_only legs/trunk; stand-up model:
                // the extra mesh collision geoms). Checked against the compiled mjlab entity.
                continue;
            }
            if name.ends_with("_collision") {
                *mm.geom_contype.add(g) = 1;
                *mm.geom_conaffinity.add(g) = 1;
                let foot = name == "left_foot_collision" || name == "right_foot_collision";
                *mm.geom_condim.add(g) = if foot { 3 } else { 1 };
                *mm.geom_priority.add(g) = if foot { 1 } else { 0 };
                if foot {
                    *mm.geom_friction.add(3 * g) = 1.0;
                }
            } else {
                *mm.geom_contype.add(g) = 0;
                *mm.geom_conaffinity.add(g) = 0;
            }
        }
        // BAM edit_spec: position servos become torque motors; joint friction/damping zeroed
        // (BAM writes them every substep), armature from the M6 params, stiff friction solref.
        let fl = bcfg.force_limit(p);
        for a in 0..mm.nu as usize {
            if *mm.actuator_trntype.add(a) != 0 {
                continue; // joint transmission only
            }
            *mm.actuator_gaintype.add(a) = 0; // FIXED
            *mm.actuator_biastype.add(a) = 0; // NONE
            let gp = sl(mm.actuator_gainprm.add(a * 10), 10);
            gp.fill(0.0);
            gp[0] = 1.0;
            sl(mm.actuator_biasprm.add(a * 10), 10).fill(0.0);
            *mm.actuator_ctrllimited.add(a) = false;
            *mm.actuator_forcelimited.add(a) = true;
            *mm.actuator_forcerange.add(2 * a) = -fl;
            *mm.actuator_forcerange.add(2 * a + 1) = fl;
            let gear = sl(mm.actuator_gear.add(a * 6), 6);
            gear.fill(0.0);
            gear[0] = 1.0;
            let j = *mm.actuator_trnid.add(2 * a) as usize;
            let d = *mm.jnt_dofadr.add(j) as usize;
            *mm.dof_armature.add(d) = p.armature;
            *mm.dof_damping.add(d) = 0.0;
            *mm.dof_frictionloss.add(d) = 0.0;
            sl(mm.dof_solref.add(2 * d), 2).copy_from_slice(&SOLREF_FRICTION);
            sl(mm.dof_solimp.add(5 * d), 5).copy_from_slice(&SOLIMP_FRICTION);
        }
    }
    // GEAS_SAVE_MODEL=<file.mjb>: write the model exactly as simulated (collision setup, servo
    // edits, solver options), e.g. to benchmark another engine on the same model.
    if let Ok(out) = std::env::var("GEAS_SAVE_MODEL") {
        if let Ok(c) = CString::new(out) {
            unsafe { mj_saveModel(m, c.as_ptr(), std::ptr::null_mut(), 0) };
        }
    }
    Ok(ModelPtr(m))
}

fn resolve_layout(m: &mjModel, cfg: &TaskCfg) -> Result<Layout, String> {
    let mut joint_names = Vec::new();
    let (mut qadr, mut dadr, mut act_of_joint) = (Vec::new(), Vec::new(), Vec::new());
    unsafe {
        for j in 0..m.njnt as usize {
            if *m.jnt_type.add(j) == 0 {
                continue; // free joint
            }
            let name = name_of(m, *m.name_jntadr.add(j));
            if name.starts_with("passive_") {
                continue;
            }
            let act = (0..m.nu as usize).find(|&a| *m.actuator_trnid.add(2 * a) as usize == j);
            let Some(a) = act else { continue };
            joint_names.push(name);
            qadr.push(*m.jnt_qposadr.add(j) as usize);
            dadr.push(*m.jnt_dofadr.add(j) as usize);
            act_of_joint.push(a);
        }
    }
    let nj = joint_names.len();
    let mut default_pos = vec![0.0; nj];
    let (mut soft_lo, mut soft_hi) = (vec![-1e9; nj], vec![1e9; nj]);
    let (mut target_lo, mut target_hi) = (vec![f64::NEG_INFINITY; nj], vec![f64::INFINITY; nj]);
    let (mut std_stand, mut std_walk, mut leg_mask) =
        (vec![1.0; nj], vec![1.0; nj], vec![false; nj]);
    for (i, n) in joint_names.iter().enumerate() {
        default_pos[i] = task::HOME
            .iter()
            .find(|(k, _)| k == n)
            .map(|x| x.1)
            .unwrap_or(0.0);
        let (s, w) = task::posture_std(n);
        if !s.is_nan() {
            leg_mask[i] = true;
            std_stand[i] = s;
            std_walk[i] = w;
        }
        let j = id_of(m, mjtObj::mjOBJ_JOINT, n) as usize;
        unsafe {
            if *m.jnt_limited.add(j) {
                let (mut lo, mut hi) = (*m.jnt_range.add(2 * j), *m.jnt_range.add(2 * j + 1));
                if cfg.real_limits {
                    if let Some(r) = task::REAL_LIMITS.iter().find(|r| r.0 == n) {
                        (lo, hi) = (lo.max(r.1), hi.min(r.2));
                    }
                    (target_lo[i], target_hi[i]) = (lo, hi);
                }
                let (c, h) = (0.5 * (lo + hi), 0.5 * (hi - lo) * cfg.soft_limit_factor);
                soft_lo[i] = c - h;
                soft_hi[i] = c + h;
            }
        }
    }
    let idx = |n: &str| {
        joint_names
            .iter()
            .position(|x| x == n)
            .ok_or(format!("joint {n} missing"))
    };
    let head_idx = [
        idx("neck_pitch")?,
        idx("head_pitch")?,
        idx("head_yaw")?,
        idx("head_roll")?,
    ];
    let body = |n: &str| {
        let b = id_of(m, mjtObj::mjOBJ_BODY, n);
        if b < 0 {
            Err(format!("body {n} missing"))
        } else {
            Ok(b as usize)
        }
    };
    let root_body = body(task::ROOT_BODY)?;
    let mut head_bodies = Vec::new();
    for n in task::HEAD_BODIES {
        if let Ok(b) = body(n) {
            head_bodies.push(b);
        }
    }
    if let Ok(b) = body(task::HEAD_BODY_ALT) {
        if !head_bodies.contains(&b) {
            head_bodies.push(b);
        }
    }
    let site = |n: &str| {
        let s = id_of(m, mjtObj::mjOBJ_SITE, n);
        if s < 0 {
            Err(format!("site {n} missing"))
        } else {
            Ok(s as usize)
        }
    };
    let geom = |n: &str| {
        let g = id_of(m, mjtObj::mjOBJ_GEOM, n);
        if g < 0 {
            Err(format!("geom {n} missing"))
        } else {
            Ok(g as usize)
        }
    };
    let feet_sites = [site(task::FEET_SITES[0])?, site(task::FEET_SITES[1])?];
    let feet_geoms = [geom(task::FEET_GEOMS[0])?, geom(task::FEET_GEOMS[1])?];
    let floor_geom = geom("floor")?;
    let mut orig_body_ipos = Vec::new();
    unsafe {
        for &b in std::iter::once(&root_body).chain(head_bodies.iter()) {
            orig_body_ipos.push([
                *m.body_ipos.add(3 * b),
                *m.body_ipos.add(3 * b + 1),
                *m.body_ipos.add(3 * b + 2),
            ]);
        }
    }
    let (orig_root_mass, orig_root_inertia) = unsafe {
        (
            *m.body_mass.add(root_body),
            [
                *m.body_inertia.add(3 * root_body),
                *m.body_inertia.add(3 * root_body + 1),
                *m.body_inertia.add(3 * root_body + 2),
            ],
        )
    };
    let legs: Vec<usize> = (0..nj).filter(|j| !head_idx.contains(j)).collect();
    let mut sit_pose = default_pos.clone();
    for (n, v) in task::SITTING_OVERRIDES {
        sit_pose[idx(n)?] = *v;
    }
    Ok(Layout {
        legs,
        sit_pose,
        nj,
        joint_names,
        qadr,
        dadr,
        act_of_joint,
        default_pos,
        soft_lo,
        soft_hi,
        target_lo,
        target_hi,
        leg_mask,
        std_stand,
        std_walk,
        head_idx,
        root_body,
        head_bodies,
        feet_sites,
        feet_geoms,
        floor_geom,
        orig_body_ipos,
        orig_root_mass,
        orig_root_inertia,
    })
}

// ───────────────────────────── per-env logic ─────────────────────────────

fn new_env_state(
    data_idx: usize,
    rng: &mut Rng,
    lay: &Layout,
    cfg: &TaskCfg,
    bcfg: &BamCfg,
    p: &M6Params,
) -> EnvState {
    let nj = lay.nj;
    // Startup randomisation (held for the whole run).
    let vin = rng.uniform(bcfg.vin_range.0, bcfg.vin_range.1);
    let drop = rng.uniform(bcfg.vin_drop_gain_range.0, bcfg.vin_drop_gain_range.1);
    let encoder_bias = (0..nj)
        .map(|_| rng.uniform(-cfg.encoder_bias, cfg.encoder_bias))
        .collect();
    let axis = [rng.normal(), rng.normal(), rng.normal()];
    let imu_q = quat_from_angle_axis(rng.f64() * cfg.imu_misalign_max_deg.to_radians(), &axis);
    let base_com_startup = [
        rng.uniform(-cfg.base_com_startup[0], cfg.base_com_startup[0]),
        rng.uniform(-cfg.base_com_startup[1], cfg.base_com_startup[1]),
        rng.uniform(-cfg.base_com_startup[2], cfg.base_com_startup[2]),
    ];
    let alpha = rng.uniform(cfg.mass_inertia_alpha.0, cfg.mass_inertia_alpha.1);
    let s = (2.0 * alpha).exp();
    EnvState {
        data_idx,
        rng: Rng(0),
        bam: BamState::new(nj, vin, drop),
        ticks: 0,
        twist: [0.0; 3],
        head_cmd: [0.0; 4],
        body_cmd: [0.0; 6],
        t_twist: 0.0,
        t_head: 0.0,
        t_body: 0.0,
        t_push: 0.0,
        action: vec![0.0; nj],
        prev_action: vec![0.0; nj],
        prev_phi: [f64::NAN; 2],
        delay: vec![0.0; (MAX_LAG + 1) * nj],
        delay_head: 0,
        encoder_bias,
        imu_q,
        imu_lag: [0, 0],
        imu_lag_timer: [0, 0],
        prev_ang_vel: [0.0; 3],
        prev_grav: [0.0, 0.0, -1.0],
        prev_joint_vel: vec![0.0; nj],
        air_time: [0.0; 2],
        contact_time: [0.0; 2],
        peak_height: [0.0; 2],
        frictionloss: vec![p.friction_base; nj],
        armature: vec![p.armature; nj],
        base_com_startup,
        body_ipos: lay.orig_body_ipos.clone(),
        root_mass: lay.orig_root_mass * s,
        root_inertia: [
            lay.orig_root_inertia[0] * s,
            lay.orig_root_inertia[1] * s,
            lay.orig_root_inertia[2] * s,
        ],
        foot_friction: rng.uniform(cfg.foot_friction.0, cfg.foot_friction.1),
        foot_found: [false; 2],
        foot_h: [0.0; 2],
        foot_force: [[0.0; 3]; 2],
        prev_vz: 0.0,
        prev_force: vec![0.0; nj],
        have_prev_force: false,
        head_bias_ema: [0.0; 4],
        slow_err: [0.0; 3],
        critic_foot_h: cfg.kind == TaskKind::Velocity,
        ep_return: 0.0,
        term_sums: [0.0; NTERMS],
    }
}

/// Write this env's private parameters into the chunk model before it steps.
#[inline]
unsafe fn apply_overlay(m: *mut mjModel, e: &EnvState, lay: &Layout, damping: f64) {
    let mm = &mut *m;
    for j in 0..lay.nj {
        let d = lay.dadr[j];
        *mm.dof_frictionloss.add(d) = e.frictionloss[j];
        *mm.dof_damping.add(d) = damping;
        *mm.dof_armature.add(d) = e.armature[j];
    }
    for (i, &b) in std::iter::once(&lay.root_body)
        .chain(lay.head_bodies.iter())
        .enumerate()
    {
        sl(mm.body_ipos.add(3 * b), 3).copy_from_slice(&e.body_ipos[i]);
    }
    *mm.body_mass.add(lay.root_body) = e.root_mass;
    sl(mm.body_inertia.add(3 * lay.root_body), 3).copy_from_slice(&e.root_inertia);
    for &g in &lay.feet_geoms {
        *mm.geom_friction.add(3 * g) = e.foot_friction;
    }
}

fn sample_twist(e: &mut EnvState, cfg: &TaskCfg) {
    let r = &mut e.rng;
    let mut t = [
        r.uniform(cfg.lin_vel_x.0, cfg.lin_vel_x.1),
        r.uniform(cfg.lin_vel_y.0, cfg.lin_vel_y.1),
        r.uniform(cfg.ang_vel_z.0, cfg.ang_vel_z.1),
    ];
    if r.f64() <= cfg.rel_forward {
        t = [t[0].abs().max(0.3), 0.0, 0.0];
    }
    if r.f64() <= cfg.rel_turn_in_place {
        t[0] = 0.0;
        t[1] = 0.0;
    }
    if cfg.rel_slow > 0.0 && r.f64() <= cfg.rel_slow {
        t = t.map(|x| x * cfg.slow_scale);
    }
    if r.f64() <= cfg.rel_standing || t[0].hypot(t[1]) + t[2].abs() < cfg.min_twist {
        t = [0.0; 3];
    }
    e.twist = t;
    e.t_twist = r.uniform(cfg.twist_resample_s.0, cfg.twist_resample_s.1);
}

fn sample_head(e: &mut EnvState, cfg: &TaskCfg) {
    for i in 0..4 {
        e.head_cmd[i] = e.rng.uniform(cfg.head_ranges[i].0, cfg.head_ranges[i].1);
    }
    e.t_head = e.rng.uniform(cfg.head_resample_s.0, cfg.head_resample_s.1);
}

fn sample_body(e: &mut EnvState, cfg: &TaskCfg) {
    for i in 0..6 {
        e.body_cmd[i] = e.rng.uniform(cfg.body_ranges[i].0, cfg.body_ranges[i].1);
    }
    if cfg.body_zero_prob > 0.0 && e.rng.f64() < cfg.body_zero_prob {
        e.body_cmd = [0.0; 6];
    }
    e.t_body = e.rng.uniform(cfg.body_resample_s.0, cfg.body_resample_s.1);
}

fn reset_env(
    m: *mut mjModel,
    d: *mut mjData,
    e: &mut EnvState,
    lay: &Layout,
    cfg: &TaskCfg,
    _bcfg: &BamCfg,
    p: &M6Params,
) {
    let nj = lay.nj;
    e.prev_phi = [f64::NAN; 2];
    // Reset-time randomisation.
    let c = cfg.com_reset;
    e.body_ipos[0] = [
        lay.orig_body_ipos[0][0] + e.base_com_startup[0] + e.rng.uniform(-c, c),
        lay.orig_body_ipos[0][1] + e.base_com_startup[1] + e.rng.uniform(-c, c),
        lay.orig_body_ipos[0][2] + e.base_com_startup[2] + e.rng.uniform(-c, c),
    ];
    let h = cfg.head_com_reset;
    for i in 1..e.body_ipos.len() {
        for k in 0..3 {
            e.body_ipos[i][k] = lay.orig_body_ipos[i][k] + e.rng.uniform(-h, h);
        }
    }
    e.bam.friction_scale = e.rng.uniform(cfg.friction_scale.0, cfg.friction_scale.1);
    for j in 0..nj {
        e.armature[j] = p.armature * e.rng.uniform(cfg.armature_scale.0, cfg.armature_scale.1);
        e.frictionloss[j] = p.friction_base * e.bam.friction_scale;
    }
    e.bam.reset();
    e.action.iter_mut().for_each(|x| *x = 0.0);
    e.prev_action.iter_mut().for_each(|x| *x = 0.0);
    for k in 0..=MAX_LAG {
        e.delay[k * nj..(k + 1) * nj].copy_from_slice(&lay.default_pos);
    }
    e.delay_head = 0;
    e.ticks = 0;
    e.ep_return = 0.0;
    e.air_time = [0.0; 2];
    e.contact_time = [0.0; 2];
    e.peak_height = [0.0; 2];
    e.slow_err = [0.0; 3];
    e.imu_lag = [e.rng.int_incl(0, 1), e.rng.int_incl(0, 1)];
    e.imu_lag_timer = [e.rng.int_incl(0, 63) as u32, e.rng.int_incl(0, 63) as u32];
    sample_twist(e, cfg);
    sample_head(e, cfg);
    sample_body(e, cfg);
    e.t_push = e.rng.uniform(cfg.push_interval_s.0, cfg.push_interval_s.1);

    unsafe {
        apply_overlay(m, e, lay, p.friction_viscous);
        mj_resetData(m, d);
        let dd = &mut *d;
        let qpos = sl(dd.qpos, (*m).nq as usize);
        let yaw = e.rng.uniform(-3.14, 3.14);
        qpos[0] = e.rng.uniform(-0.5, 0.5);
        qpos[1] = e.rng.uniform(-0.5, 0.5);
        qpos[2] = e.rng.uniform(cfg.reset_z.0, cfg.reset_z.1);
        let q = quat_from_angle_axis(yaw, &[0.0, 0.0, 1.0]);
        qpos[3..7].copy_from_slice(&q);
        for j in 0..nj {
            qpos[lay.qadr[j]] = lay.default_pos[j];
        }
        if cfg.kind == TaskKind::StandUp {
            set_random_ground_state(qpos, e, lay, cfg);
        }
        mj_forward(m, d);
        for f in 0..2 {
            e.foot_h[f] = *(*d).site_xpos.add(3 * lay.feet_sites[f] + 2);
        }
        e.foot_found = [false; 2];
        e.foot_force = [[0.0; 3]; 2];
        let (av, gv) = base_ang_vel_and_gravity(d);
        e.prev_ang_vel = av;
        e.prev_grav = gv;
    }
    e.prev_joint_vel.iter_mut().for_each(|x| *x = 0.0);
    e.head_bias_ema = [0.0; 4];
}

/// Replica `set_random_ground_state`: face down / face up / sitting / standing, random yaw.
/// Overwrites trunk z and orientation (x, y stay from reset_base); sitting also sets the sit
/// keyframe plus N(0, std) on every servo joint. Root velocity is already zero.
fn set_random_ground_state(qpos: &mut [f64], e: &mut EnvState, lay: &Layout, cfg: &TaskCfg) {
    let su = &cfg.su;
    let r = &mut e.rng;
    let p = su.ground_mix;
    let total: f64 = p.iter().sum();
    let (p_fd, p_fu, p_sit) = (
        p[0] / total,
        (p[0] + p[1]) / total,
        (p[0] + p[1] + p[2]) / total,
    );
    let yaw = r.uniform(-std::f64::consts::PI, std::f64::consts::PI);
    let (cy, sy) = ((yaw * 0.5).cos(), (yaw * 0.5).sin());
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let face_down = [s * cy, -s * sy, s * cy, s * sy];
    let fu = [s * cy, s * sy, -s * cy, s * sy];
    let pitch = r.uniform(-1.0, 1.0) * su.sit_tilt_max;
    let roll = r.uniform(-1.0, 1.0) * su.sit_tilt_max;
    let (cp, sp, cr, sr) = (
        (pitch * 0.5).cos(),
        (pitch * 0.5).sin(),
        (roll * 0.5).cos(),
        (roll * 0.5).sin(),
    );
    let sitting = [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ];
    let u = r.f64();
    let theta = r.uniform(-1.0, 1.0) * su.face_up_roll_max;
    let (ct, st) = ((theta * 0.5).cos(), (theta * 0.5).sin());
    let face_up = [
        fu[0] * ct - fu[3] * st,
        fu[1] * ct + fu[2] * st,
        fu[2] * ct - fu[1] * st,
        fu[0] * st + fu[3] * ct,
    ];
    let z_prone = r.uniform(su.prone_z.0, su.prone_z.1);
    let z_sit = r.uniform(su.sit_z.0, su.sit_z.1);
    let z_stand = r.uniform(su.stand_z.0, su.stand_z.1);
    let (quat, z) = if u < p_fd {
        (face_down, z_prone)
    } else if u < p_fu {
        (face_up, z_prone)
    } else if u < p_sit {
        (sitting, z_sit)
    } else {
        (sitting, z_stand)
    };
    qpos[2] = z;
    qpos[3..7].copy_from_slice(&quat);
    if (p_fu..p_sit).contains(&u) {
        for j in 0..lay.nj {
            qpos[lay.qadr[j]] = lay.sit_pose[j] + r.normal() * su.sit_joint_noise_std;
        }
    }
}

#[inline]
unsafe fn base_ang_vel_and_gravity(d: *mut mjData) -> (V3, V3) {
    let dd = &*d;
    let qpos = std::slice::from_raw_parts(dd.qpos, 7);
    let qvel = std::slice::from_raw_parts(dd.qvel, 6);
    let q: Q = [qpos[3], qpos[4], qpos[5], qpos[6]];
    (
        [qvel[3], qvel[4], qvel[5]],
        quat_rotate_inv(&q, &[0.0, 0.0, -1.0]),
    )
}

/// One control tick for one env. Returns (reward, done, timeout).
#[allow(clippy::too_many_arguments)]
/// This substep's command delay. A fixed delay (paired checks) draws nothing, so the env's random
/// stream (commands, pushes, noise) stays the same as on the GPU servo, which has its own.
#[inline]
fn draw_lag(rng: &mut Rng, (lo, hi): (usize, usize)) -> usize {
    if lo == hi {
        lo
    } else {
        rng.int_incl(lo, hi)
    }
}

fn step_env(
    m: *mut mjModel,
    d: *mut mjData,
    e: &mut EnvState,
    action: &[f32],
    lay: &Layout,
    cfg: &TaskCfg,
    bcfg: &BamCfg,
    p: &M6Params,
) -> (f64, bool, bool) {
    let nj = lay.nj;
    let dt_tick = cfg.timestep * cfg.decimation as f64;
    e.prev_action.copy_from_slice(&e.action);
    for j in 0..nj {
        e.action[j] = action[j] as f64;
    }
    let mut target = [0.0f64; 32];
    for j in 0..nj {
        target[j] = (lay.default_pos[j] + e.action[j]).clamp(lay.target_lo[j], lay.target_hi[j]);
    }
    let (mut q, mut dq, mut ext, mut prev_act, mut torque) = (
        [0.0f64; 32],
        [0.0f64; 32],
        [0.0f64; 32],
        [0.0f64; 32],
        [0.0f64; 32],
    );
    let mut fric = vec![0.0f64; 0];
    let _ = &mut fric;

    unsafe {
        let mm = &*m;
        let nv = mm.nv as usize;
        // Velocity push (interval event).
        e.t_push -= dt_tick;
        if e.t_push <= 0.0 {
            let qvel = sl((*d).qvel, nv);
            qvel[0] += e.rng.uniform(-cfg.push_vel, cfg.push_vel);
            qvel[1] += e.rng.uniform(-cfg.push_vel, cfg.push_vel);
            e.t_push = e.rng.uniform(cfg.push_interval_s.0, cfg.push_interval_s.1);
        }
        let mut fl = [0.0f64; 32];
        let mut qfrc_friction = vec![0.0f64; nv];
        for _ in 0..cfg.decimation {
            // Actuator command delay: push this substep's target, read a lagged one (3..6 substeps).
            e.delay_head = (e.delay_head + 1) % (MAX_LAG + 1);
            e.delay[e.delay_head * nj..(e.delay_head + 1) * nj].copy_from_slice(&target[..nj]);
            let lag = draw_lag(&mut e.rng, cfg.act_delay_lag);
            let slot = (e.delay_head + MAX_LAG + 1 - lag) % (MAX_LAG + 1);
            let mut lagged = [0.0f64; 32];
            lagged[..nj].copy_from_slice(&e.delay[slot * nj..(slot + 1) * nj]);

            let dd = &mut *d;
            let qpos = std::slice::from_raw_parts(dd.qpos, mm.nq as usize);
            let qvel = std::slice::from_raw_parts(dd.qvel, nv);
            let bias = std::slice::from_raw_parts(dd.qfrc_bias, nv);
            let cons = std::slice::from_raw_parts(dd.qfrc_constraint, nv);
            let qact = std::slice::from_raw_parts(dd.qfrc_actuator, nv);
            // Our own DOF-friction constraint force from the previous solve (strip it from the load).
            qfrc_friction.iter_mut().for_each(|x| *x = 0.0);
            let nefc = dd.nefc as usize;
            if nefc > 0 {
                let ty = std::slice::from_raw_parts(dd.efc_type, nefc);
                let id = std::slice::from_raw_parts(dd.efc_id, nefc);
                let f = std::slice::from_raw_parts(dd.efc_force, nefc);
                for i in 0..nefc {
                    if ty[i] == FRICTION_DOF {
                        qfrc_friction[id[i] as usize] += f[i];
                    }
                }
            }
            for j in 0..nj {
                let (qa, da) = (lay.qadr[j], lay.dadr[j]);
                q[j] = qpos[qa];
                dq[j] = qvel[da];
                ext[j] = -bias[da] + cons[da] - qfrc_friction[da];
                prev_act[j] = qact[da];
            }
            let damping = bam::compute(
                p,
                bcfg,
                &mut e.bam,
                &lagged[..nj],
                &q[..nj],
                &dq[..nj],
                &ext[..nj],
                &prev_act[..nj],
                cfg.timestep,
                &mut torque[..nj],
                &mut fl[..nj],
            );
            e.frictionloss[..nj].copy_from_slice(&fl[..nj]);
            let ctrl = sl(dd.ctrl, mm.nu as usize);
            for j in 0..nj {
                ctrl[lay.act_of_joint[j]] = torque[j];
            }
            apply_overlay(m, e, lay, damping);
            mj_step(m, d);
        }
        mj_subtreeVel(m, d);
    }
    e.ticks += 1;

    // ── Sensors ──
    let (rew, done, tout) = unsafe { rewards_and_terms(m, d, e, lay, cfg, dt_tick) };
    e.ep_return += rew;

    // Command timers.
    e.t_twist -= dt_tick;
    if e.t_twist <= 0.0 {
        sample_twist(e, cfg);
    }
    e.t_head -= dt_tick;
    if e.t_head <= 0.0 {
        sample_head(e, cfg);
    }
    e.t_body -= dt_tick;
    if e.t_body <= 0.0 {
        sample_body(e, cfg);
    }
    (rew, done, tout)
}

/// What the walking rewards read besides qpos/qvel: foot contacts and forces, self contacts, foot
/// site heights and horizontal speeds, root-body angular velocity (world), root subtree angular
/// momentum. From mjData (CPU) or from Geas GPU physics's exports.
#[derive(Clone, Copy, Default)]
pub(crate) struct Sens {
    pub found: [bool; 2],
    pub force: [[f64; 3]; 2],
    pub self_hits: f64,
    pub foot_h: [f64; 2],
    pub foot_vxy: [f64; 2],
    pub root_angvel: [f64; 3],
    pub angmom: [f64; 3],
}

/// Sensors from mjData after mj_step (or mj_forward) and mj_subtreeVel.
unsafe fn sens_mj(m: *mut mjModel, d: *mut mjData, lay: &Layout) -> Sens {
    let mm = &*m;
    let dd = &*d;
    // Feet contact sensor (foot geom vs floor) and self-collision (robot vs robot).
    let mut found = [false; 2];
    let mut self_hits = 0.0f64; // mjlab contact sensor "found" = number of matched contacts
    let mut force = [[0.0f64; 3]; 2];
    let ncon = dd.ncon as usize;
    if ncon > 0 {
        let cons = std::slice::from_raw_parts(dd.contact, ncon);
        for (ci, c) in cons.iter().enumerate() {
            let (g1, g2) = (c.geom[0] as usize, c.geom[1] as usize);
            for f in 0..2 {
                let fg = lay.feet_geoms[f];
                if (g1 == fg && g2 == lay.floor_geom) || (g2 == fg && g1 == lay.floor_geom) {
                    found[f] = true;
                    // Net contact force on the foot, world frame (normal points geom1 -> geom2).
                    let mut f6 = [0.0f64; 6];
                    mj_contactForce(m, d, ci as i32, &mut f6);
                    let sgn = if g2 == fg { 1.0 } else { -1.0 };
                    for k in 0..3 {
                        force[f][k] += sgn
                            * (f6[0] * c.frame[k]
                                + f6[1] * c.frame[3 + k]
                                + f6[2] * c.frame[6 + k]);
                    }
                }
            }
            if *mm.geom_bodyid.add(g1) != 0 && *mm.geom_bodyid.add(g2) != 0 {
                self_hits += 1.0;
            }
        }
    }
    // Feet site kinematics (flat ground: height = site z).
    let mut foot_h = [0.0; 2];
    let mut foot_vxy = [0.0; 2];
    for f in 0..2 {
        let s = lay.feet_sites[f];
        foot_h[f] = *dd.site_xpos.add(3 * s + 2);
        let mut v = [0.0f64; 6];
        mj_objectVelocity(m, d, mjtObj::mjOBJ_SITE as i32, s as i32, &mut v, 0);
        foot_vxy[f] = (v[3] * v[3] + v[4] * v[4]).sqrt();
    }

    let mut bv = [0.0f64; 6];
    mj_objectVelocity(
        m,
        d,
        mjtObj::mjOBJ_BODY as i32,
        lay.root_body as i32,
        &mut bv,
        0,
    );
    let am = std::slice::from_raw_parts(dd.subtree_angmom.add(3 * lay.root_body), 3);
    Sens {
        found,
        force,
        self_hits,
        foot_h,
        foot_vxy,
        root_angvel: [bv[0], bv[1], bv[2]],
        angmom: [am[0], am[1], am[2]],
    }
}

unsafe fn rewards_and_terms(
    m: *mut mjModel,
    d: *mut mjData,
    e: &mut EnvState,
    lay: &Layout,
    cfg: &TaskCfg,
    dt: f64,
) -> (f64, bool, bool) {
    let sn = sens_mj(m, d, lay);
    rewards_and_terms_with(m, d, e, lay, cfg, dt, &sn)
}

unsafe fn rewards_and_terms_with(
    m: *mut mjModel,
    d: *mut mjData,
    e: &mut EnvState,
    lay: &Layout,
    cfg: &TaskCfg,
    dt: f64,
    sn: &Sens,
) -> (f64, bool, bool) {
    let mm = &*m;
    let dd = &*d;
    let nj = lay.nj;
    let qpos = std::slice::from_raw_parts(dd.qpos, mm.nq as usize);
    let qvel = std::slice::from_raw_parts(dd.qvel, mm.nv as usize);
    let quat: Q = [qpos[3], qpos[4], qpos[5], qpos[6]];
    let lin_b = quat_rotate_inv(&quat, &[qvel[0], qvel[1], qvel[2]]);
    let ang_b: V3 = [qvel[3], qvel[4], qvel[5]];
    let grav_b = quat_rotate_inv(&quat, &[0.0, 0.0, -1.0]);
    let tw = e.twist;
    let total_cmd = (tw[0] * tw[0] + tw[1] * tw[1]).sqrt() + tw[2].abs();
    let active = if total_cmd > cfg.command_threshold {
        1.0
    } else {
        0.0
    };

    let found = sn.found;
    let self_hits = sn.self_hits;
    let force = sn.force;
    let mut first_contact = [false; 2];
    for f in 0..2 {
        if found[f] {
            first_contact[f] = e.air_time[f] > 0.0;
            e.contact_time[f] += dt;
            if first_contact[f] {
                e.contact_time[f] = dt;
            }
        } else {
            e.contact_time[f] = 0.0;
        }
    }
    let foot_h = sn.foot_h;
    let foot_vxy = sn.foot_vxy;
    e.foot_found = found;
    e.foot_h = foot_h;
    e.foot_force = force;
    if cfg.kind == TaskKind::StandUp {
        for f in 0..2 {
            e.air_time[f] = if found[f] { 0.0 } else { e.air_time[f] + dt };
        }
        return standup_rewards(m, d, e, lay, cfg, dt, self_hits);
    }

    let mut r = 0.0;
    // track_linear_velocity
    let lin_err = (tw[0] - lin_b[0]).powi(2) + (tw[1] - lin_b[1]).powi(2) + lin_b[2].powi(2);
    {
        let t = cfg.w_track_lin * (-lin_err / cfg.std_track_lin.powi(2)).exp();
        r += t;
        e.term_sums[0] += t;
    }
    // track_angular_velocity
    let ang_err = (tw[2] - ang_b[2]).powi(2) + ang_b[0].powi(2) + ang_b[1].powi(2);
    {
        let t = cfg.w_track_ang * (-ang_err / cfg.std_track_ang.powi(2)).exp();
        r += t;
        e.term_sums[1] += t;
    }
    // upright (root body)
    {
        let t = cfg.w_upright
            * (-(grav_b[0].powi(2) + grav_b[1].powi(2)) / cfg.std_upright.powi(2)).exp();
        r += t;
        e.term_sums[2] += t;
    }
    // variable_posture (legs only)
    let walking = total_cmd >= cfg.walking_threshold;
    let (mut acc, mut cnt) = (0.0f64, 0.0f64);
    for j in 0..nj {
        if lay.leg_mask[j] {
            let s = if walking {
                lay.std_walk[j]
            } else {
                lay.std_stand[j]
            };
            acc += (qpos[lay.qadr[j]] - lay.default_pos[j]).powi(2) / (s * s);
            cnt += 1.0;
        }
    }
    {
        let t = cfg.w_pose * (-acc / cnt.max(1.0)).exp();
        r += t;
        e.term_sums[3] += t;
    }
    // body_angular_velocity_penalty (world xy)
    let bv = [
        sn.root_angvel[0],
        sn.root_angvel[1],
        sn.root_angvel[2],
        0.0,
        0.0,
        0.0,
    ];
    {
        let t = cfg.w_body_ang_vel * (bv[0] * bv[0] + bv[1] * bv[1]);
        r += t;
        e.term_sums[4] += t;
    }
    // angular_momentum_penalty (root subtree)
    let am = &sn.angmom[..];
    {
        let t = cfg.w_angmom * (am[0] * am[0] + am[1] * am[1] + am[2] * am[2]);
        r += t;
        e.term_sums[5] += t;
    }
    // joint_pos_limits (soft limits, factor 0.9)
    let mut lim = 0.0;
    for j in 0..nj {
        let x = qpos[lay.qadr[j]];
        lim += (lay.soft_lo[j] - x).max(0.0) + (x - lay.soft_hi[j]).max(0.0);
    }
    {
        let t = cfg.w_dof_pos_limits * lim;
        r += t;
        e.term_sums[6] += t;
    }
    // action_rate_l2
    let ar: f64 = (0..nj)
        .map(|j| (e.action[j] - e.prev_action[j]).powi(2))
        .sum();
    {
        let t = cfg.w_action_rate * ar;
        r += t;
        e.term_sums[7] += t;
    }
    // feet_air_time
    let mut air = 0.0;
    for f in 0..2 {
        if e.air_time[f] > cfg.air_time_range.0 && e.air_time[f] < cfg.air_time_range.1 {
            air += 1.0;
        }
    }
    {
        let t = cfg.w_air_time * air * active;
        r += t;
        e.term_sums[8] += t;
    }
    // feet_clearance
    let clr: f64 = (0..2)
        .map(|f| (foot_h[f] - cfg.foot_target_height).abs() * foot_vxy[f])
        .sum();
    {
        let t = cfg.w_foot_clearance * clr * active;
        r += t;
        e.term_sums[9] += t;
    }
    // feet_swing_height (evaluated at landing)
    let mut sw = 0.0;
    for f in 0..2 {
        if !found[f] {
            e.peak_height[f] = e.peak_height[f].max(foot_h[f]);
        }
        if first_contact[f] {
            sw += (e.peak_height[f] / cfg.foot_target_height - 1.0).powi(2);
            e.peak_height[f] = 0.0;
        }
    }
    {
        let t = cfg.w_foot_swing * sw * active;
        r += t;
        e.term_sums[10] += t;
    }
    // feet_slip
    let slip: f64 = (0..2)
        .map(|f| {
            if found[f] {
                foot_vxy[f] * foot_vxy[f]
            } else {
                0.0
            }
        })
        .sum();
    {
        let t = cfg.w_foot_slip * slip * active;
        r += t;
        e.term_sums[11] += t;
    }
    // self_collision_cost
    {
        let t = cfg.w_self_collision * self_hits;
        r += t;
        e.term_sums[12] += t;
    }
    // head_pose_tracking
    let mut hp = 0.0;
    for (i, &j) in lay.head_idx.iter().enumerate() {
        let err = qpos[lay.qadr[j]] - lay.default_pos[j] - e.head_cmd[i];
        hp += (-(err / cfg.std_head_pose).powi(2)).exp();
    }
    {
        let t = cfg.w_head_pose * hp / 4.0;
        r += t;
        e.term_sums[13] += t;
    }
    // Sharper tracking of the stride-averaged speed (velocity-real)
    if cfg.w_slow_lin != 0.0 || cfg.w_slow_ang != 0.0 {
        let k = (dt / cfg.slow_track_tau).min(1.0);
        for (s, x) in e.slow_err.iter_mut().zip([tw[0] - lin_b[0], tw[1] - lin_b[1], tw[2] - ang_b[2]]) {
            *s += k * (x - *s);
        }
        let s = e.slow_err;
        let lin = cfg.w_slow_lin * (-(s[0] * s[0] + s[1] * s[1]) / cfg.std_slow_lin.powi(2)).exp();
        let ang = cfg.w_slow_ang * (-(s[2] * s[2]) / cfg.std_slow_ang.powi(2)).exp();
        r += lin + ang;
        e.term_sums[14] += lin;
        e.term_sums[15] += ang;
    }

    // Air-time bookkeeping after the reward reads it (mjlab sensor updates before rewards,
    // so we advance it here for the next tick).
    for f in 0..2 {
        e.air_time[f] = if found[f] { 0.0 } else { e.air_time[f] + dt };
    }

    // Terminations.
    let tilt = (-grav_b[2]).clamp(-1.0, 1.0).acos();
    let nan = !qpos.iter().all(|x| x.is_finite()) || !qvel.iter().all(|x| x.is_finite());
    let fell = tilt > cfg.fell_over_angle || nan;
    let tout = e.ticks >= cfg.episode_ticks;
    (r * dt, fell || tout, tout && !fell)
}

#[inline]
fn smoothstep(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Stand-up rewards and terminations (docs/standup-spec.md). Contacts and air time are already
/// updated by the caller. Returns (reward * dt, done, timeout).
unsafe fn standup_rewards(
    m: *mut mjModel,
    d: *mut mjData,
    e: &mut EnvState,
    lay: &Layout,
    cfg: &TaskCfg,
    dt: f64,
    self_hits: f64,
) -> (f64, bool, bool) {
    let mm = &*m;
    let dd = &*d;
    let su = &cfg.su;
    let nj = lay.nj;
    let qpos = std::slice::from_raw_parts(dd.qpos, mm.nq as usize);
    let qvel = std::slice::from_raw_parts(dd.qvel, mm.nv as usize);
    let (qw, qx, qy, qz) = (qpos[3], qpos[4], qpos[5], qpos[6]);
    let z = qpos[2];
    let vz = qvel[2];
    let tilt_sq = 2.0 * (qx * qx + qy * qy);
    let tilt_deg = (1.0 - tilt_sq).clamp(-1.0, 1.0).acos().to_degrees();
    let upright_gate = smoothstep((z - su.gate_z.0) / (su.gate_z.1 - su.gate_z.0))
        * smoothstep((su.gate_tilt_deg.1 - tilt_deg) / (su.gate_tilt_deg.1 - su.gate_tilt_deg.0));
    let fresh = e.ticks <= 1;

    // Leg pose errors vs HOME.
    let nl = lay.legs.len() as f64;
    let (mut g_sum, mut l1_sum, mut sq_sum) = (0.0, 0.0, 0.0);
    for &j in &lay.legs {
        let err = qpos[lay.qadr[j]] - lay.default_pos[j];
        g_sum += (-(err / su.std_pose_legs).powi(2)).exp();
        l1_sum += err.abs();
        sq_sum += err * err;
    }
    // World-frame trunk angular velocity.
    let mut bv = [0.0f64; 6];
    mj_objectVelocity(
        m,
        d,
        mjtObj::mjOBJ_BODY as i32,
        lay.root_body as i32,
        &mut bv,
        0,
    );
    let w_xy_sq = bv[0] * bv[0] + bv[1] * bv[1];

    let mut r = 0.0;
    let mut ts = [0.0f64; 23];
    let mut add = |i: usize, t: f64, r: &mut f64| {
        *r += t;
        ts[i] += t;
    };
    // Lying gate for the roll-then-kneel shaping: body-frame gravity g (upright: (0,0,-1); on the back:
    // x = -1; face down: x = +1; on a side: |y| = 1). Scales are 1 (no effect) in the replica task.
    let g = quat_rotate_inv(&[qw, qx, qy, qz], &[0.0, 0.0, -1.0]);
    let lying = 1.0 - smoothstep((-g[2] - su.lying_cos.0) / (su.lying_cos.1 - su.lying_cos.0));
    let pose_scale = 1.0 - (1.0 - su.lying_pose_scale) * lying;
    // 0 pose_stand_legs
    add(0, su.w_pose_legs * g_sum / nl * pose_scale, &mut r);
    // 1 head_pose_tracking + 2 head_pose_bias (EMA of gated error)
    let mut hp = 0.0;
    let mut herr = [0.0f64; 4];
    for (i, &j) in lay.head_idx.iter().enumerate() {
        herr[i] = qpos[lay.qadr[j]] - lay.default_pos[j] - e.head_cmd[i];
        hp += (-(herr[i] / cfg.std_head_pose).powi(2)).exp();
    }
    add(1, cfg.w_head_pose * hp / 4.0, &mut r);
    if fresh {
        e.head_bias_ema = [0.0; 4];
    }
    let alpha = (dt / su.head_bias_tau_s.max(1e-6)).min(1.0);
    let mut hb = 0.0;
    for i in 0..4 {
        e.head_bias_ema[i] = (1.0 - alpha) * e.head_bias_ema[i] + alpha * herr[i] * upright_gate;
        hb += e.head_bias_ema[i].abs();
    }
    add(2, su.w_head_bias * (-hb / 4.0) * upright_gate, &mut r);
    // 3 pose_stand_l1
    add(3, su.w_pose_l1 * (-l1_sum / nl) * pose_scale, &mut r);
    // 4, 5, 6 height
    add(
        4,
        su.w_height * (-((z - task::STAND_Z) / su.std_height).powi(2)).exp(),
        &mut r,
    );
    add(
        5,
        su.w_height_sharp * (-((z - task::STAND_Z) / su.std_height_sharp).powi(2)).exp(),
        &mut r,
    );
    add(6, su.w_height_l1 * (-(z - task::STAND_Z).abs()), &mut r);
    // 7 com_upward_velocity
    add(
        7,
        su.w_com_up
            * if z < su.com_up_max_z {
                vz.max(0.0)
            } else {
                0.0
            },
        &mut r,
    );
    // 8 gentle_rise: -|a_z|
    let a_z = if fresh { 0.0 } else { (vz - e.prev_vz) / dt };
    e.prev_vz = vz;
    add(8, su.w_gentle * (-a_z.abs()), &mut r);
    // 9 arrival_damping (gated w_xy^2)
    add(9, su.w_arrival * w_xy_sq * upright_gate, &mut r);
    // 10 upright_linear, 11 upright_sharp
    add(10, su.w_upright_lin * (1.0 - tilt_sq), &mut r);
    let ss = smoothstep((z - task::SIT_Z) / (task::STAND_Z - task::SIT_Z));
    add(
        11,
        su.w_upright_sharp * (-tilt_sq / su.std_upright_sharp.powi(2)).exp() * ss,
        &mut r,
    );
    // 12 standing_composite
    let (hs, us, ps) = su.composite_std;
    let comp = (-((z - task::STAND_Z) / hs).powi(2)).exp()
        * (-tilt_sq / (us * us)).exp()
        * (-(sq_sum / nl) / (ps * ps)).exp();
    add(12, su.w_composite * comp, &mut r);
    // 13 body_pose_tracking (z, roll, pitch)
    let roll = (2.0 * (qw * qx + qy * qz)).atan2(1.0 - 2.0 * (qx * qx + qy * qy));
    let pitch = (2.0 * (qw * qy - qz * qx)).clamp(-1.0, 1.0).asin();
    let bc = e.body_cmd;
    let a = su.body_track_angle_std;
    let bt = ((-((z - (task::STAND_Z + bc[2])) / su.body_track_z_std).powi(2)).exp()
        + (-((roll - bc[3]) / a).powi(2)).exp()
        + (-((pitch - bc[4]) / a).powi(2)).exp())
        / 3.0;
    add(13, su.w_body_track * bt, &mut r);
    // 14 action_rate_l2 (scaled down while lying in the roll variant)
    let ar: f64 = (0..nj)
        .map(|j| (e.action[j] - e.prev_action[j]).powi(2))
        .sum();
    let ar_scale = 1.0 - (1.0 - su.lying_action_rate_scale) * lying;
    add(14, cfg.w_action_rate * ar * ar_scale, &mut r);
    // 15 joint_torque_rate_l2 (previous forces kept across episodes, as in the replica)
    let af = std::slice::from_raw_parts(dd.actuator_force, mm.nu as usize);
    let mut tr = 0.0;
    for j in 0..nj {
        let f = af[lay.act_of_joint[j]];
        if e.have_prev_force {
            tr += (f - e.prev_force[j]).powi(2);
        }
        e.prev_force[j] = f;
    }
    e.have_prev_force = true;
    add(15, su.w_torque_rate * tr, &mut r);
    // 16 body_ang_vel, 17 angular_momentum
    add(16, cfg.w_body_ang_vel * w_xy_sq, &mut r);
    let am = std::slice::from_raw_parts(dd.subtree_angmom.add(3 * lay.root_body), 3);
    add(
        17,
        cfg.w_angmom * (am[0] * am[0] + am[1] * am[1] + am[2] * am[2]),
        &mut r,
    );
    // 18 self_collisions
    add(18, cfg.w_self_collision * self_hits, &mut r);
    // 19 dof_pos_limits
    let mut lim = 0.0;
    for j in 0..nj {
        let x = qpos[lay.qadr[j]];
        lim += (lay.soft_lo[j] - x).max(0.0) + (x - lay.soft_hi[j]).max(0.0);
    }
    add(19, cfg.w_dof_pos_limits * lim, &mut r);
    // 20 roll_to_side: on a side or face down beats lying on the back.
    // 21 tuck_to_kneel: legs folded toward the sitting pose while lying.
    if su.w_side != 0.0 || su.w_tuck != 0.0 {
        let side = g[1].abs().max(g[0].max(0.0));
        let tk: f64 = lay
            .legs
            .iter()
            .map(|&j| (-((qpos[lay.qadr[j]] - lay.sit_pose[j]) / su.std_tuck).powi(2)).exp())
            .sum::<f64>()
            / nl;
        if su.shaping_progress {
            // Potentials are 1 when not lying, so getting up never lowers them.
            let phi = [side * lying + (1.0 - lying), tk * lying + (1.0 - lying)];
            for (k, w) in [(0usize, su.w_side), (1usize, su.w_tuck)] {
                let prev = e.prev_phi[k];
                let t = if prev.is_nan() {
                    0.0
                } else {
                    w * (su.shaping_gamma * phi[k] - prev) / dt
                };
                add(20 + k, t, &mut r);
            }
            e.prev_phi = phi;
        } else {
            add(20, su.w_side * side * lying, &mut r);
            add(21, su.w_tuck * tk * lying, &mut r);
        }
    }
    // 22 joint_speed_limit: squared excess leg-joint speed over joint_vel_max (standup-smooth only).
    if su.w_joint_vel != 0.0 {
        let ex: f64 = lay
            .legs
            .iter()
            .map(|&j| {
                (qvel[lay.dadr[j]].abs() - su.joint_vel_max)
                    .max(0.0)
                    .powi(2)
            })
            .sum();
        add(22, su.w_joint_vel * ex, &mut r);
    }
    for (i, t) in ts.iter().enumerate() {
        e.term_sums[i] += t;
    }

    let nan = !qpos.iter().all(|x| x.is_finite()) || !qvel.iter().all(|x| x.is_finite());
    let tout = e.ticks >= cfg.episode_ticks;
    (r * dt, nan || tout, tout && !nan)
}

/// Actor observation (61 for 14 joints): ang_vel, gravity, joint_pos_rel(+bias), joint_vel(lag 1),
/// last_action, twist, head_cmd, body_cmd. IMU terms use a per-env mounting rotation, noise and a
/// 0..1 tick lag resampled every 64 ticks.
fn write_obs(
    o: &mut [f32],
    d: *mut mjData,
    e: &mut EnvState,
    lay: &Layout,
    cfg: &TaskCfg,
    fresh: bool,
) {
    let nj = lay.nj;
    let (av, gv, qpos, qvel) = unsafe {
        let (av, gv) = base_ang_vel_and_gravity(d);
        let dd = &*d;
        let qpos =
            std::slice::from_raw_parts(dd.qpos, lay.qadr.iter().max().copied().unwrap_or(0) + 1);
        let qvel =
            std::slice::from_raw_parts(dd.qvel, lay.dadr.iter().max().copied().unwrap_or(0) + 1);
        (av, gv, qpos, qvel)
    };
    for k in 0..2 {
        if e.imu_lag_timer[k] == 0 {
            e.imu_lag[k] = e.rng.int_incl(0, 1);
            e.imu_lag_timer[k] = cfg.imu_lag_update_period;
        }
        e.imu_lag_timer[k] -= 1;
    }
    let av_used = if e.imu_lag[0] == 1 && !fresh {
        e.prev_ang_vel
    } else {
        av
    };
    let gv_used = if e.imu_lag[1] == 1 && !fresh {
        e.prev_grav
    } else {
        gv
    };
    e.prev_ang_vel = av;
    e.prev_grav = gv;
    let av_m = quat_rotate(&e.imu_q, &av_used);
    let gv_m = quat_rotate(&e.imu_q, &gv_used);
    let mut i = 0;
    for k in 0..3 {
        o[i] = (av_m[k] + e.rng.uniform(-cfg.noise_ang_vel, cfg.noise_ang_vel)) as f32;
        i += 1;
    }
    for k in 0..3 {
        o[i] = (gv_m[k] + e.rng.uniform(-cfg.noise_gravity, cfg.noise_gravity)) as f32;
        i += 1;
    }
    for j in 0..nj {
        let v = qpos[lay.qadr[j]] - lay.default_pos[j] + e.encoder_bias[j];
        o[i] = (v + e.rng.uniform(-cfg.noise_joint_pos, cfg.noise_joint_pos)) as f32;
        i += 1;
    }
    for j in 0..nj {
        let v = e.prev_joint_vel[j];
        o[i] = (v + e.rng.uniform(-cfg.noise_joint_vel, cfg.noise_joint_vel)) as f32;
        e.prev_joint_vel[j] = qvel[lay.dadr[j]];
        i += 1;
    }
    for j in 0..nj {
        o[i] = e.action[j] as f32;
        i += 1;
    }
    for k in 0..3 {
        o[i] = e.twist[k] as f32;
        i += 1;
    }
    for k in 0..4 {
        o[i] = e.head_cmd[k] as f32;
        i += 1;
    }
    for k in 0..6 {
        o[i] = e.body_cmd[k] as f32;
        i += 1;
    }
    debug_assert_eq!(i, o.len());
}

/// Critic observation (76 for 14 joints), no noise (mjlab critic group has corruption off):
/// base_lin_vel 3, base_ang_vel 3, projected_gravity 3, joint_pos_rel J (unbiased), joint_vel J,
/// last_action J, twist 3, foot_height 2, foot_air_time 2, foot_contact 2,
/// foot_contact_forces 6 (sign * log1p|f|), head_cmd 4, body_cmd 6.
fn write_critic(o: &mut [f32], _m: *mut mjModel, d: *mut mjData, e: &EnvState, lay: &Layout) {
    let nj = lay.nj;
    unsafe {
        let dd = &*d;
        let qpos =
            std::slice::from_raw_parts(dd.qpos, lay.qadr.iter().max().copied().unwrap_or(0) + 1);
        let qvel = std::slice::from_raw_parts(
            dd.qvel,
            lay.dadr.iter().max().copied().unwrap_or(0).max(5) + 1,
        );
        let quat: Q = [qpos[3], qpos[4], qpos[5], qpos[6]];
        let lin_b = quat_rotate_inv(&quat, &[qvel[0], qvel[1], qvel[2]]);
        let grav = quat_rotate_inv(&quat, &[0.0, 0.0, -1.0]);
        let mut i = 0;
        let mut put = |v: f64, i: &mut usize| {
            o[*i] = v as f32;
            *i += 1;
        };
        for k in 0..3 {
            put(lin_b[k], &mut i);
        }
        for k in 0..3 {
            put(qvel[3 + k], &mut i);
        }
        for k in 0..3 {
            put(grav[k], &mut i);
        }
        for j in 0..nj {
            put(qpos[lay.qadr[j]] - lay.default_pos[j], &mut i);
        }
        for j in 0..nj {
            put(qvel[lay.dadr[j]], &mut i);
        }
        for j in 0..nj {
            put(e.action[j], &mut i);
        }
        for k in 0..3 {
            put(e.twist[k], &mut i);
        }
        if e.critic_foot_h {
            for f in 0..2 {
                put(e.foot_h[f], &mut i);
            }
        }
        for f in 0..2 {
            put(e.air_time[f], &mut i);
        }
        for f in 0..2 {
            put(if e.foot_found[f] { 1.0 } else { 0.0 }, &mut i);
        }
        for f in 0..2 {
            for k in 0..3 {
                let x = e.foot_force[f][k];
                put(x.signum() * x.abs().ln_1p(), &mut i);
            }
        }
        for k in 0..4 {
            put(e.head_cmd[k], &mut i);
        }
        for k in 0..6 {
            put(e.body_cmd[k], &mut i);
        }
        debug_assert_eq!(i, o.len());
    }
}

// ───────────────────────────── GPU physics backend ─────────────────────────────
//
// Same env, physics stepped by Geas GPU physics (geas-gpu's v4 kernels) for every env at once.
// Per control tick: actions and pushes on the CPU; per substep the BAM servo model on the CPU
// (all envs in parallel, reading the loads the GPU exported for the previous substep), controls,
// frictionloss, damping and armature written to the GPU, one GPU substep for all envs, state
// copied back into each env's mjData; then one mj_forward per env so rewards, observations and
// resets run unchanged. Not supported per env on the GPU (yet): body mass, inertia and CoM
// randomisation; call `disable_body_dr` for runs that compare the two backends.

#[cfg(all(feature = "gpu", target_os = "macos"))]
pub(crate) mod gpu_backend {
    use super::*;
    use crate::servo_gpu::{self, ServoLayout};
    use geas_gpu::stepper::{EnvExports, GpuStepper, PreKernel};

    pub struct GpuBackend {
        pub st: GpuStepper,
        /// Servo model on the GPU (default; GEAS_GPU_SERVO=0 keeps it on the CPU).
        servo: Option<ServoLayout>,
        /// Reward sensors from the GPU exports instead of a CPU mj_forward per env (walking task;
        /// default; GEAS_GPU_SENS=0 keeps mj_forward).
        gpu_sens: bool,
        /// (pair index, foot index) of the pairs whose friction is the foot's.
        foot_pairs: Vec<(usize, usize)>,
        targets: Vec<f64>,
        pub gpu_seconds: f64,
        /// GEAS_PROFILE=1: seconds per phase (tick start, GPU job incl. copies, tick end), ticks.
        prof: Option<([f64; 3], u64)>,
    }

    /// Raw pointer that may cross rayon threads: every chunk writes a disjoint range of worlds.
    #[derive(Clone, Copy)]
    struct P(*mut f32);
    unsafe impl Send for P {}
    unsafe impl Sync for P {}
    impl P {
        #[inline]
        fn p(self) -> *mut f32 {
            self.0
        }
    }

    impl BatchEnv {
        /// Switch this env to Geas GPU physics (macOS). Resets every env.
        pub fn enable_gpu(&mut self) -> Result<(), String> {
            let m = unsafe { &*self.base.0 };
            let (nq, nv, nu) = (m.nq as usize, m.nv as usize, m.nu as usize);
            let gpu_servo = std::env::var("GEAS_GPU_SERVO")
                .map(|x| x != "0")
                .unwrap_or(true);
            let gpu_sens = self.cfg.kind == TaskKind::Velocity
                && std::env::var("GEAS_GPU_SENS")
                    .map(|x| x != "0")
                    .unwrap_or(true);
            // Sensor exports: foot sites, root body angular velocity and subtree angular momentum,
            // one contact group per foot (pairs where the foot mesh meets the floor).
            let probe = GpuStepper::new(m, 1)?;
            let mut group_of_pair = vec![-1i32; probe.pair_mesh_decides.len()];
            for p in 0..group_of_pair.len() {
                for f in 0..2 {
                    if probe.pair_mesh_geom[p] as usize == self.layout.feet_geoms[f] {
                        group_of_pair[p] = f as i32;
                    }
                }
            }
            drop(probe);
            let lay = &self.layout;
            let root_is_tree_root = unsafe { *m.body_parentid.add(lay.root_body) } == 0;
            let exports = EnvExports {
                sites: lay
                    .feet_sites
                    .iter()
                    .map(|&si| unsafe {
                        (
                            *m.site_bodyid.add(si),
                            [
                                *m.site_pos.add(3 * si),
                                *m.site_pos.add(3 * si + 1),
                                *m.site_pos.add(3 * si + 2),
                            ],
                        )
                    })
                    .collect(),
                bodies: vec![lay.root_body as i32],
                angmom_body: root_is_tree_root.then_some(lay.root_body as i32),
                group_of_pair,
                ngroups: 2,
            };
            let aux_stride = GpuStepper::aux_stride_for(nv, Some(&exports));
            let src = servo_gpu::source(
                &self.params,
                &self.bam_cfg,
                &self.layout,
                &self.cfg,
                nq,
                nv,
                nu,
                aux_stride,
                None,
            );
            let sl = ServoLayout::new(self.layout.nj);
            let pre = gpu_servo.then(|| PreKernel {
                src: &src,
                kernel: servo_gpu::KERNEL,
                state_floats: sl.floats,
            });
            let gpu_sens = gpu_sens && root_is_tree_root;
            // Body randomisation (root and head inertial frames, root mass and inertia) as
            // per-world parameters. GEAS_GPU_BDR=0 leaves the GPU on the model's values (test only).
            let gpu_bdr = std::env::var("GEAS_GPU_BDR").map(|x| x != "0").unwrap_or(true);
            let dr_bodies: Vec<i32> = if gpu_bdr {
                std::iter::once(self.layout.root_body)
                    .chain(self.layout.head_bodies.iter().copied())
                    .map(|b| b as i32)
                    .collect()
            } else {
                Vec::new()
            };
            let st = GpuStepper::build_with(m, self.num_envs, pre, Some(exports), &dr_bodies)?;
            let mut foot_pairs = Vec::new();
            for p in 0..st.pair_mesh_decides.len() {
                if st.pair_mesh_decides[p] {
                    for f in 0..2 {
                        if st.pair_mesh_geom[p] as usize == self.layout.feet_geoms[f] {
                            foot_pairs.push((p, f));
                        }
                    }
                }
            }
            eprintln!(
                "geas_core: GPU physics on, {} envs, solver layout {} ({} B), foot pairs {:?}, servo model on the {}, reward sensors from the {}",
                self.num_envs, st.layout.0, st.layout.1, foot_pairs, if gpu_servo { "GPU" } else { "CPU" }, if gpu_sens { "GPU" } else { "CPU (mj_forward)" }
            );
            let nj = self.layout.nj;
            let prof = std::env::var("GEAS_PROFILE").ok().map(|_| ([0.0; 3], 0u64));
            self.gpu = Some(GpuBackend {
                st,
                servo: gpu_servo.then_some(sl),
                gpu_sens,
                foot_pairs,
                targets: vec![0.0; self.num_envs * nj],
                gpu_seconds: 0.0,
                prof,
            });
            self.reset_all();
            Ok(())
        }

        /// Copy every env's state and parameters into the GPU (after resets).
        pub(crate) fn gpu_upload_all(&mut self) {
            let Some(g) = self.gpu.as_ref() else { return };
            let mut w = 0;
            for ch in &self.chunks {
                for e in &ch.envs {
                    upload_world(g, w, ch.datas[e.data_idx].0, e, &self.layout, &self.params);
                    w += 1;
                }
            }
        }

        pub(crate) fn step_gpu(&mut self, actions: &[f32]) {
            let nj = self.layout.nj;
            let od = self.obs_dim;
            let cd = self.critic_dim;
            self.common_step += 1;
            if self.curriculum {
                apply_curriculum(&mut self.cfg, self.common_step);
                self.keep_body_dr_off();
            }
            let (cfg, bcfg, p, lay) = (&self.cfg, &self.bam_cfg, &self.params, &self.layout);
            let g = self.gpu.as_mut().unwrap();
            let (nq, nv, nu) = (g.st.nq, g.st.nv, g.st.nu);
            let dt_tick = cfg.timestep * cfg.decimation as f64;
            let gq = P(g.st.qpos().as_mut_ptr());
            let gv = P(g.st.qvel().as_mut_ptr());
            let gc = P(g.st.ctrl().as_mut_ptr());
            let gd = P(g.st.dofp().as_mut_ptr());
            let ga = P(g.st.aux().as_ptr() as *mut f32);
            let astride = g.st.aux_stride;
            let tg = P(g.targets.as_mut_ptr() as *mut f32);
            let starts: Vec<usize> = self
                .chunks
                .iter()
                .scan(0usize, |s, c| {
                    let o = *s;
                    *s += c.envs.len();
                    Some(o)
                })
                .collect();

            let t0 = std::time::Instant::now();
            // Tick start: actions, targets, pushes; state into the GPU.
            self.chunks
                .par_iter_mut()
                .zip(starts.par_iter())
                .for_each(|(ch, &w0)| unsafe {
                    let tgt = tg.p() as *mut f64;
                    for (k, e) in ch.envs.iter_mut().enumerate() {
                        let w = w0 + k;
                        let d = ch.datas[e.data_idx].0;
                        e.prev_action.copy_from_slice(&e.action);
                        for j in 0..nj {
                            e.action[j] = actions[w * nj + j] as f64;
                            *tgt.add(w * nj + j) =
                                (lay.default_pos[j] + e.action[j]).clamp(lay.target_lo[j], lay.target_hi[j]);
                        }
                        e.t_push -= dt_tick;
                        let qvel = sl((*d).qvel, nv);
                        if e.t_push <= 0.0 {
                            qvel[0] += e.rng.uniform(-cfg.push_vel, cfg.push_vel);
                            qvel[1] += e.rng.uniform(-cfg.push_vel, cfg.push_vel);
                            e.t_push = e.rng.uniform(cfg.push_interval_s.0, cfg.push_interval_s.1);
                        }
                        for i in 0..nv {
                            *gv.p().add(w * nv + i) = qvel[i] as f32;
                        }
                    }
                });

            let t1 = std::time::Instant::now();
            if let Some(svl) = g.servo.as_ref() {
                // Servo model on the GPU: this tick's targets in, then every substep (servo kernel,
                // front kernel, solver kernel) in one GPU job.
                let ps = P(g.st.pre_state().as_mut_ptr());
                let sn = svl.floats;
                let toff = svl.target;
                self.chunks
                    .par_iter_mut()
                    .zip(starts.par_iter())
                    .for_each(|(ch, &w0)| unsafe {
                        let tgt = tg.p() as *const f64;
                        for k in 0..ch.envs.len() {
                            let w = w0 + k;
                            for j in 0..nj {
                                *ps.p().add(w * sn + toff + j) = *tgt.add(w * nj + j) as f32;
                            }
                        }
                    });
                g.gpu_seconds += g.st.step(cfg.decimation);
                self.chunks
                    .par_iter_mut()
                    .zip(starts.par_iter())
                    .for_each(|(ch, &w0)| unsafe {
                        for (k, e) in ch.envs.iter_mut().enumerate() {
                            let w = w0 + k;
                            let d = ch.datas[e.data_idx].0;
                            let qpos = sl((*d).qpos, nq);
                            let qvel = sl((*d).qvel, nv);
                            for i in 0..nq {
                                qpos[i] = *gq.p().add(w * nq + i) as f64;
                            }
                            for i in 0..nv {
                                qvel[i] = *gv.p().add(w * nv + i) as f64;
                            }
                            // Mirror the servo outputs for the CPU-side mj_forward (rewards, obs).
                            let ctrl = sl((*d).ctrl, nu);
                            for a in 0..nu {
                                ctrl[a] = *gc.p().add(w * nu + a) as f64;
                            }
                            for j in 0..nj {
                                e.frictionloss[j] =
                                    *gd.p().add(w * 3 * nv + 2 * nv + lay.dadr[j]) as f64;
                            }
                        }
                    });
            } else {
                for _ in 0..cfg.decimation {
                    // Servo model per env, from the previous substep's loads.
                    self.chunks.par_iter_mut().zip(starts.par_iter()).for_each(
                        |(ch, &w0)| unsafe {
                            let tgt = tg.p() as *const f64;
                            for (k, e) in ch.envs.iter_mut().enumerate() {
                                let w = w0 + k;
                                let d = ch.datas[e.data_idx].0;
                                e.delay_head = (e.delay_head + 1) % (MAX_LAG + 1);
                                for j in 0..nj {
                                    e.delay[e.delay_head * nj + j] = *tgt.add(w * nj + j);
                                }
                                let lag = draw_lag(&mut e.rng, cfg.act_delay_lag);
                                let slot = (e.delay_head + MAX_LAG + 1 - lag) % (MAX_LAG + 1);
                                let mut lagged = [0.0f64; 32];
                                lagged[..nj].copy_from_slice(&e.delay[slot * nj..(slot + 1) * nj]);
                                let (mut q, mut dq, mut ext, mut pa, mut torque, mut fl) = (
                                    [0.0f64; 32],
                                    [0.0f64; 32],
                                    [0.0f64; 32],
                                    [0.0f64; 32],
                                    [0.0f64; 32],
                                    [0.0f64; 32],
                                );
                                let qpos = sl((*d).qpos, nq);
                                let qvel = sl((*d).qvel, nv);
                                let aux = ga.p().add(w * astride);
                                for j in 0..nj {
                                    let (qa, da) = (lay.qadr[j], lay.dadr[j]);
                                    q[j] = qpos[qa];
                                    dq[j] = qvel[da];
                                    ext[j] = -(*aux.add(da) as f64) + *aux.add(2 * nv + da) as f64;
                                    pa[j] = *aux.add(nv + da) as f64;
                                }
                                let damping = bam::compute(
                                    p,
                                    bcfg,
                                    &mut e.bam,
                                    &lagged[..nj],
                                    &q[..nj],
                                    &dq[..nj],
                                    &ext[..nj],
                                    &pa[..nj],
                                    cfg.timestep,
                                    &mut torque[..nj],
                                    &mut fl[..nj],
                                );
                                e.frictionloss[..nj].copy_from_slice(&fl[..nj]);
                                let ctrl = sl((*d).ctrl, nu);
                                for j in 0..nj {
                                    let a = lay.act_of_joint[j];
                                    ctrl[a] = torque[j];
                                    *gc.p().add(w * nu + a) = torque[j] as f32;
                                    let da = lay.dadr[j];
                                    *gd.p().add(w * 3 * nv + da) = damping as f32;
                                    *gd.p().add(w * 3 * nv + nv + da) = e.armature[j] as f32;
                                    *gd.p().add(w * 3 * nv + 2 * nv + da) = fl[j] as f32;
                                }
                            }
                        },
                    );
                    g.gpu_seconds += g.st.step(1);
                    // State back into each env's mjData.
                    self.chunks.par_iter_mut().zip(starts.par_iter()).for_each(
                        |(ch, &w0)| unsafe {
                            for (k, e) in ch.envs.iter().enumerate() {
                                let w = w0 + k;
                                let d = ch.datas[e.data_idx].0;
                                let qpos = sl((*d).qpos, nq);
                                let qvel = sl((*d).qvel, nv);
                                for i in 0..nq {
                                    qpos[i] = *gq.p().add(w * nq + i) as f64;
                                }
                                for i in 0..nv {
                                    qvel[i] = *gv.p().add(w * nv + i) as f64;
                                }
                            }
                        },
                    );
                }
            }
            let t2 = std::time::Instant::now();

            // Tick end: forward kinematics/contacts on the CPU for rewards and observations.
            let mut jobs = Vec::with_capacity(self.chunks.len());
            let mut cr = &mut self.critic[..];
            let (mut o, mut r, mut dn, mut to) = (
                &mut self.obs[..],
                &mut self.rew[..],
                &mut self.done[..],
                &mut self.timeout[..],
            );
            for ch in self.chunks.iter_mut() {
                let n = ch.envs.len();
                let (o1, o2) = o.split_at_mut(n * od);
                let (r1, r2) = r.split_at_mut(n);
                let (d1, d2) = dn.split_at_mut(n);
                let (t1, t2) = to.split_at_mut(n);
                let (c1, c2) = cr.split_at_mut(n * cd);
                jobs.push((ch, o1, r1, d1, t1, c1));
                cr = c2;
                o = o2;
                r = r2;
                dn = d2;
                to = t2;
            }
            let g = self.gpu.as_ref().unwrap();
            let finished: Vec<(Vec<f64>, Vec<usize>)> = jobs
                .into_par_iter()
                .zip(starts.par_iter())
                .map(|((ch, o, r, dd, t, c), &w0)| {
                    let mut fin = Vec::new();
                    let mut resets = Vec::new();
                    let m = ch.model.0;
                    for (k, e) in ch.envs.iter_mut().enumerate() {
                        let d = ch.datas[e.data_idx].0;
                        e.ticks += 1;
                        let (rew, done, tout) = if g.gpu_sens {
                            // Sensors of the last substep's start state, as mjData after mj_step.
                            let sn = sens_gpu(&g.st, w0 + k);
                            unsafe { rewards_and_terms_with(m, d, e, lay, cfg, dt_tick, &sn) }
                        } else {
                            unsafe {
                                apply_overlay(m, e, lay, p.friction_viscous);
                                mj_forward(m, d);
                                mj_subtreeVel(m, d);
                                rewards_and_terms(m, d, e, lay, cfg, dt_tick)
                            }
                        };
                        e.ep_return += rew;
                        e.t_twist -= dt_tick;
                        if e.t_twist <= 0.0 {
                            sample_twist(e, cfg);
                        }
                        e.t_head -= dt_tick;
                        if e.t_head <= 0.0 {
                            sample_head(e, cfg);
                        }
                        e.t_body -= dt_tick;
                        if e.t_body <= 0.0 {
                            sample_body(e, cfg);
                        }
                        r[k] = rew as f32;
                        dd[k] = done as u8;
                        t[k] = tout as u8;
                        if done {
                            fin.push(e.ep_return);
                            reset_env(m, d, e, lay, cfg, bcfg, p);
                            resets.push(k);
                        }
                        write_critic(&mut c[k * cd..(k + 1) * cd], m, d, e, lay);
                        write_obs(&mut o[k * od..(k + 1) * od], d, e, lay, cfg, done);
                    }
                    for k in resets.iter_mut() {
                        let e = &ch.envs[*k];
                        upload_world(g, w0 + *k, ch.datas[e.data_idx].0, e, lay, p);
                    }
                    (fin, resets)
                })
                .collect();
            for (f, _) in finished {
                self.finished_returns.extend(f);
            }
            let t3 = std::time::Instant::now();
            if let Some((acc, n)) = self.gpu.as_mut().unwrap().prof.as_mut() {
                acc[0] += (t1 - t0).as_secs_f64();
                acc[1] += (t2 - t1).as_secs_f64();
                acc[2] += (t3 - t2).as_secs_f64();
                *n += 1;
                if *n % 500 == 0 {
                    let k = 1e3 / *n as f64;
                    eprintln!("geas_core profile, ms per tick over {n} ticks: tick start {:.2}, GPU job + copies {:.2}, tick end (mj_forward, rewards, obs, resets) {:.2}", acc[0] * k, acc[1] * k, acc[2] * k);
                }
            }
        }
    }

    /// Every per-world input buffer of the stepper, with its floats per world.
    fn world_buffers(st: &GpuStepper) -> Vec<(&'static str, usize, &mut [f32])> {
        vec![
            ("qpos", st.nq, st.qpos()),
            ("qvel", st.nv, st.qvel()),
            ("ctrl", st.nu, st.ctrl()),
            ("dof params", 3 * st.nv, st.dofp()),
            ("pair friction", st.np1, st.pair_frictions()),
            ("warm start", st.nv, st.qacc_warm()),
            ("loads and exports", st.aux_stride, st.aux_mut()),
            ("servo state", st.pre_state_floats, st.pre_state()),
            ("body params", 7 * st.dr_bodies.len(), st.body_params()),
        ]
    }

    /// Index of the constraint-row count in `world_outputs` (Newton iterations follow it).
    fn outputs_rows(st: &GpuStepper) -> usize {
        world_buffers(st).iter().map(|(_, n, _)| *n).sum()
    }

    /// Which buffer and element a float of `world_outputs` is.
    fn float_name(st: &GpuStepper, mut i: usize) -> String {
        for (name, n, _) in world_buffers(st) {
            if i < n {
                return format!("{name}[{i}]");
            }
            i -= n;
        }
        match i {
            0 => "constraint rows".into(),
            1 => "Newton iterations".into(),
            k => format!("mesh-mesh contacts[{}]", k - 2),
        }
    }

    /// Everything a world's step produces, as bits: its input buffers after the step, plus its
    /// constraint rows, Newton iterations and mesh-mesh contacts of the last substep. The length
    /// varies with the contact counts; worlds that differ in length differ.
    fn world_outputs(st: &GpuStepper, w: usize) -> Vec<u32> {
        let mut v = Vec::new();
        for (_, n, b) in world_buffers(st) {
            if n > 0 {
                v.extend(b[w * n..(w + 1) * n].iter().map(|x| x.to_bits()));
            }
        }
        let (r, i) = st.rows_iters(w);
        v.push(r.to_bits());
        v.push(i.to_bits());
        // Mesh-mesh slots: the count and the contacts it covers, which is all the front kernel
        // reads. Entries past the count are left from earlier substeps by design.
        let stride = geas_gpu::msl_mm::MM_STRIDE;
        let mmc = st.mm_contacts();
        for s in 0..st.nmm {
            let r = &mmc[(w * st.nmm + s) * stride..(w * st.nmm + s + 1) * stride];
            let n = (r[0] as usize).min(4);
            v.extend(r[..1 + 7 * n].iter().map(|x| x.to_bits()));
        }
        v
    }

    impl BatchEnv {
        /// Neighbour check: a world's result must have the same bits whatever the other worlds
        /// hold. A compiler or kernel bug that lets worlds share a register or memory (as nvcc
        /// 12.8-13.4 did in mmp_sgs_uwlab's CUDA kernel) shows up here. Needs `enable_gpu`.
        ///
        /// Runs `warm` ticks of random actions so worlds differ, snapshots every per-world GPU
        /// buffer, then steps `ticks` control ticks on the GPU alone (servo, self collisions,
        /// physics) four times from that snapshot: as it is, again as it is (run to run), with
        /// the worlds in reverse order, shuffled, and with every odd world given another world's
        /// state. Each world's outputs must match the first run's for the same start, bit for bit.
        pub fn neighbour_check(&mut self, warm: usize, ticks: usize) -> (String, bool) {
            let nj = self.layout.nj;
            let mut r = Rng::seeded(17);
            for _ in 0..warm {
                let a: Vec<f32> = (0..self.num_envs * nj)
                    .map(|_| (r.normal() * 0.3) as f32)
                    .collect();
                self.step(&a);
            }
            let nsub = self.cfg.decimation * ticks;
            let g = self.gpu.as_ref().expect("enable_gpu first");
            let st = &g.st;
            let nw = st.nw;
            let snap: Vec<(usize, Vec<f32>)> = world_buffers(st)
                .into_iter()
                .map(|(_, n, b)| (n, b.to_vec()))
                .collect();
            // Load the snapshot with world w taking the start state of world src[w], then step.
            // `bump`: a world whose first velocity is moved by one unit in the last place.
            let run = |src: &[usize], bump: Option<usize>| -> Vec<Vec<u32>> {
                for ((n, s), (_, _, b)) in snap.iter().zip(world_buffers(st)) {
                    for w in 0..nw {
                        b[w * n..(w + 1) * n].copy_from_slice(&s[src[w] * n..(src[w] + 1) * n]);
                    }
                }
                if let Some(w) = bump {
                    let v = &mut st.qvel()[w * st.nv];
                    *v = f32::from_bits(v.to_bits() ^ 1);
                }
                st.step(nsub);
                (0..nw).map(|w| world_outputs(st, w)).collect()
            };
            let ident: Vec<usize> = (0..nw).collect();
            let base = run(&ident, None);
            // Control: the check must see a one-ulp change, and only in the world that had it.
            let probe = nw / 3;
            let bumped = run(&ident, Some(probe));
            let changed: Vec<usize> = (0..nw).filter(|&w| bumped[w] != base[w]).collect();
            let control_ok = changed == [probe];
            let mut shuffled = ident.clone();
            for i in (1..nw).rev() {
                shuffled.swap(i, r.int_incl(0, i));
            }
            let odd: Vec<usize> = (0..nw)
                .map(|w| if w % 2 == 1 { (w + nw / 2) % nw } else { w })
                .collect();
            let cases: [(&str, Vec<usize>); 4] = [
                ("run to run", ident.clone()),
                ("reversed", (0..nw).rev().collect()),
                ("shuffled", shuffled),
                ("odd worlds swapped", odd),
            ];
            let mut ok = control_ok;
            let mut rep = format!(
                "{nw} worlds, {ticks} ticks ({nsub} substeps), {} floats per world: control (one ulp in world {probe}): {} changed{};",
                base[0].len(),
                if changed.len() == 1 { format!("world {}", changed[0]) } else { format!("{} worlds", changed.len()) },
                if control_ok { "" } else { " (FAIL: expected only that world)" },
            );
            for (name, src) in cases.iter() {
                let out = run(src, None);
                // World w started from world src[w]'s state, so it must end as base[src[w]].
                let bad: Vec<usize> = (0..nw).filter(|&w| out[w] != base[src[w]]).collect();
                ok &= bad.is_empty();
                rep += &format!(" {name}: {} of {nw} differ", bad.len());
                for &w in bad.iter().take(3) {
                    let (o, b) = (&out[w], &base[src[w]]);
                    let len = o.len().min(b.len());
                    let diff: Vec<usize> = (0..len).filter(|&i| o[i] != b[i]).collect();
                    let i = diff.first().copied().unwrap_or(len);
                    let at = |x: &Vec<u32>| x.get(i).map(|v| f32::from_bits(*v).to_string()).unwrap_or("none".into());
                    rep += &format!(
                        " [world {w} (start of {}): {} floats differ ({} vs {} floats), first {} ({} vs {}), rows/iters {}/{} vs {}/{}]",
                        src[w],
                        diff.len(),
                        o.len(),
                        b.len(),
                        float_name(st, i),
                        at(o),
                        at(b),
                        f32::from_bits(o[outputs_rows(st)]),
                        f32::from_bits(o[outputs_rows(st) + 1]),
                        f32::from_bits(b[outputs_rows(st)]),
                        f32::from_bits(b[outputs_rows(st) + 1]),
                    );
                }
                rep += ";";
            }
            // The GPU state has moved on from the CPU's mjData: use a fresh env after this check.
            (rep, ok)
        }
    }

    impl BatchEnv {
        /// GPU sensor exports vs mjData (mj_forward + mj_subtreeVel at the same start state, with
        /// the controls and dof parameters the GPU used). Needs `enable_gpu`; walking task.
        /// Runs `warm` ticks of random actions first so states look like training. Returns a report
        /// and whether it passed.
        pub fn sensor_check(&mut self, warm: usize) -> (String, bool) {
            const QACC_TOL: f64 = 1e-3;
            let nj = self.layout.nj;
            let mut r = Rng::seeded(11);
            for _ in 0..warm {
                let a: Vec<f32> = (0..self.num_envs * nj)
                    .map(|_| (r.normal() * 0.3) as f32)
                    .collect();
                self.step(&a);
            }
            let g = self.gpu.as_ref().expect("enable_gpu first");
            let st = &g.st;
            let (nq, nv, nu) = (st.nq, st.nv, st.nu);
            // GEAS_SENS_SHIFT=d: move every robot d metres along x and y first (far from the origin).
            if let Some(sh) = std::env::var("GEAS_SENS_SHIFT").ok().and_then(|x| x.parse::<f32>().ok()) {
                let q = st.qpos();
                for w in 0..st.nw {
                    q[w * nq] += sh;
                    q[w * nq + 1] += sh;
                }
            }
            let q0: Vec<f32> = st.qpos().to_vec();
            let v0: Vec<f32> = st.qvel().to_vec();
            st.step(1);
            // The solver's answer for this substep (kept as the next warm start).
            let qa: Vec<f32> = st.qacc_warm().to_vec();
            let mut qe: Vec<f64> = Vec::new();
            let (lay, p) = (&self.layout, &self.params);
            let (gc, gd) = (st.ctrl(), st.dofp());
            let (mut n, mut found_mis, mut self_mis) = (0usize, 0usize, 0usize);
            let (mut eh, mut ev, mut ew, mut ea, mut ef, mut amax, mut fmax) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let mut fe: Vec<f64> = Vec::new();
            let mut w = 0;
            for ch in self.chunks.iter_mut() {
                let m = ch.model.0;
                for e in ch.envs.iter_mut() {
                    let d = ch.datas[e.data_idx].0;
                    unsafe {
                        let dd = &mut *d;
                        for i in 0..nq {
                            *dd.qpos.add(i) = q0[w * nq + i] as f64;
                        }
                        for i in 0..nv {
                            *dd.qvel.add(i) = v0[w * nv + i] as f64;
                        }
                        for a in 0..nu {
                            *dd.ctrl.add(a) = gc[w * nu + a] as f64;
                        }
                        for j in 0..nj {
                            let da = lay.dadr[j];
                            e.frictionloss[j] = gd[w * 3 * nv + 2 * nv + da] as f64;
                            e.armature[j] = gd[w * 3 * nv + nv + da] as f64;
                        }
                        apply_overlay(m, e, lay, p.friction_viscous);
                        mj_forward(m, d);
                        mj_subtreeVel(m, d);
                        let c = sens_mj(m, d, lay);
                        let gs = sens_gpu(st, w);
                        let (mut dq, mut qm) = (0.0f64, 1.0f64);
                        for i in 0..nv {
                            let a = *dd.qacc.add(i);
                            qm = qm.max(a.abs());
                            dq = dq.max((a - qa[w * nv + i] as f64).abs());
                        }
                        qe.push(dq / qm);
                        for f in 0..2 {
                            eh = eh.max((c.foot_h[f] - gs.foot_h[f]).abs());
                            ev = ev.max((c.foot_vxy[f] - gs.foot_vxy[f]).abs());
                            if c.found[f] != gs.found[f] {
                                found_mis += 1;
                            }
                            let mut d2 = 0.0f64;
                            for k in 0..3 {
                                fmax = fmax.max(c.force[f][k].abs());
                                ef = ef.max((c.force[f][k] - gs.force[f][k]).abs());
                                d2 += (c.force[f][k] - gs.force[f][k]).powi(2);
                            }
                            if c.found[f] {
                                fe.push(d2.sqrt());
                            }
                        }
                        for k in 0..3 {
                            ew = ew.max((c.root_angvel[k] - gs.root_angvel[k]).abs());
                            amax = amax.max(c.angmom[k].abs());
                            ea = ea.max((c.angmom[k] - gs.angmom[k]).abs());
                        }
                        if (c.self_hits > 0.0) != (gs.self_hits > 0.0) {
                            self_mis += 1;
                        }
                    }
                    n += 1;
                    w += 1;
                }
            }
            fe.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let q = |p: f64| {
                if fe.is_empty() {
                    0.0
                } else {
                    fe[((fe.len() - 1) as f64 * p) as usize]
                }
            };
            let (fmed, f99) = (q(0.5), q(0.99));
            qe.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let qq = |p: f64| qe[((qe.len() - 1) as f64 * p) as usize];
            let (qmed, q99) = (qq(0.5), qq(0.99));
            // Contact forces come from two solvers (different starts, 10 iterations): judged on the
            // 99th percentile; everything kinematic must match to float precision.
            let ok = eh < 1e-5
                && ev < 1e-3
                && ew < 1e-3
                && ea < 1e-3 * amax.max(1e-3)
                && f99 < 1e-2 * fmax.max(1.0)
                && q99 < QACC_TOL
                && found_mis * 200 <= n;
            let rep = format!(
                "{n} envs after {warm} ticks: foot height max err {eh:.1e} m, foot speed {ev:.1e} m/s, root angular velocity {ew:.1e} rad/s, angular momentum {ea:.1e} (largest {amax:.2e}), foot force error median {fmed:.1e} N, p99 {f99:.1e} N, max {ef:.1e} N (largest force {fmax:.2}), acceleration relative error median {qmed:.1e}, p99 {q99:.1e}, foot contact flag mismatches {found_mis}, self-contact mismatches {self_mis}  {}",
                if ok { "PASS" } else { "FAIL" }
            );
            (rep, ok)
        }
    }

    /// Reward sensors of world `w` from the GPU exports (foot groups 0 and 1, sites 0 and 1).
    fn sens_gpu(st: &GpuStepper, w: usize) -> Sens {
        let nv = st.nv;
        let a = &st.aux()[w * st.aux_stride..(w + 1) * st.aux_stride];
        let ex = st.exports.as_ref().unwrap();
        let (ns, nb) = (ex.sites.len(), ex.bodies.len());
        let e_site = 3 * nv;
        let e_bv = e_site + 6 * ns;
        let e_am = e_bv + 3 * nb;
        let e_grp = e_am + 3 * ex.angmom_body.is_some() as usize;
        let e_self = e_grp + 4 * ex.ngroups;
        let mut sn = Sens::default();
        for f in 0..2 {
            let g = &a[e_grp + 4 * f..e_grp + 4 * f + 4];
            sn.found[f] = g[0] > 0.0;
            sn.force[f] = [g[1] as f64, g[2] as f64, g[3] as f64];
            let si = &a[e_site + 6 * f..e_site + 6 * f + 6];
            sn.foot_h[f] = si[2] as f64;
            sn.foot_vxy[f] = ((si[3] * si[3] + si[4] * si[4]) as f64).sqrt();
        }
        sn.self_hits = a[e_self] as f64;
        sn.root_angvel = [a[e_bv] as f64, a[e_bv + 1] as f64, a[e_bv + 2] as f64];
        sn.angmom = [a[e_am] as f64, a[e_am + 1] as f64, a[e_am + 2] as f64];
        sn
    }

    /// One env's state, solver warmstart, loads (from its mjData after reset's mj_forward) and
    /// parameters into the GPU.
    fn upload_world(
        g: &GpuBackend,
        w: usize,
        d: *mut mjData,
        e: &EnvState,
        lay: &Layout,
        p: &M6Params,
    ) {
        let st = &g.st;
        let (nq, nv) = (st.nq, st.nv);
        unsafe {
            let dd = &*d;
            let qpos = std::slice::from_raw_parts(dd.qpos, nq);
            let qvel = std::slice::from_raw_parts(dd.qvel, nv);
            let gq = st.qpos().as_mut_ptr();
            let gv = st.qvel().as_mut_ptr();
            let gw = st.qacc_warm().as_mut_ptr();
            for i in 0..nq {
                *gq.add(w * nq + i) = qpos[i] as f32;
            }
            for i in 0..nv {
                *gv.add(w * nv + i) = qvel[i] as f32;
                *gw.add(w * nv + i) = 0.0;
            }
            // Loads the servo model reads on the first substep: qfrc_bias, qfrc_actuator,
            // qfrc_constraint minus the dof friction rows.
            let aux = st.aux().as_ptr() as *mut f32;
            let bias = std::slice::from_raw_parts(dd.qfrc_bias, nv);
            let act = std::slice::from_raw_parts(dd.qfrc_actuator, nv);
            let cons = std::slice::from_raw_parts(dd.qfrc_constraint, nv);
            let mut fric = vec![0.0f64; nv];
            let nefc = dd.nefc as usize;
            if nefc > 0 {
                let ty = std::slice::from_raw_parts(dd.efc_type, nefc);
                let id = std::slice::from_raw_parts(dd.efc_id, nefc);
                let f = std::slice::from_raw_parts(dd.efc_force, nefc);
                for i in 0..nefc {
                    if ty[i] == FRICTION_DOF {
                        fric[id[i] as usize] += f[i];
                    }
                }
            }
            let a0 = w * st.aux_stride;
            for i in 0..nv {
                *aux.add(a0 + i) = bias[i] as f32;
                *aux.add(a0 + nv + i) = act[i] as f32;
                *aux.add(a0 + 2 * nv + i) = (cons[i] - fric[i]) as f32;
            }
            let gd = st.dofp().as_mut_ptr();
            for j in 0..lay.nj {
                let da = lay.dadr[j];
                *gd.add(w * 3 * nv + da) = p.friction_viscous as f32;
                *gd.add(w * 3 * nv + nv + da) = e.armature[j] as f32;
                *gd.add(w * 3 * nv + 2 * nv + da) = e.frictionloss[j] as f32;
            }
            if !st.dr_bodies.is_empty() {
                // Slots: root body, then head bodies (as `body_ipos`); mass and inertia of the root.
                let bp = st.body_params().as_mut_ptr().add(w * 7 * st.dr_bodies.len());
                for (i, ip) in e.body_ipos.iter().enumerate() {
                    for k in 0..3 {
                        *bp.add(7 * i + k) = ip[k] as f32;
                    }
                }
                *bp.add(3) = e.root_mass as f32;
                for k in 0..3 {
                    *bp.add(4 + k) = e.root_inertia[k] as f32;
                }
            }
            let gp = st.pair_frictions().as_mut_ptr();
            for &(pi, _f) in &g.foot_pairs {
                *gp.add(w * st.np1 + pi) = e.foot_friction as f32;
            }
            let gc = st.ctrl().as_mut_ptr();
            for a in 0..st.nu {
                *gc.add(w * st.nu + a) = *dd.ctrl.add(a) as f32;
            }
            if let Some(svl) = g.servo.as_ref() {
                // Servo state after a reset (bam.reset, delay ring at the default pose).
                let s = st.pre_state().as_mut_ptr().add(w * svl.floats);
                let nj = lay.nj;
                *s.add(servo_gpu::S_HEAD) = 0.0;
                if (*s.add(servo_gpu::S_RNG)).to_bits() == 0 {
                    // xorshift32 seed, kept across resets.
                    let mut x = (w as u32).wrapping_mul(2654435761).wrapping_add(0x9E3779B9);
                    x ^= x >> 16;
                    *s.add(servo_gpu::S_RNG) = f32::from_bits(x | 1);
                }
                *s.add(servo_gpu::S_PENDING) = 1.0;
                *s.add(servo_gpu::S_VIN) = e.bam.vin as f32;
                *s.add(servo_gpu::S_DROP) = e.bam.drop_gain as f32;
                *s.add(servo_gpu::S_KP) = e.bam.kp_scale as f32;
                *s.add(servo_gpu::S_KD) = e.bam.kd_scale as f32;
                *s.add(servo_gpu::S_FSC) = e.bam.friction_scale as f32;
                for j in 0..nj {
                    *s.add(servo_gpu::S_QS + j) = 0.0;
                    *s.add(svl.prev + j) = e.bam.prev_motor_torque[j] as f32;
                    *s.add(svl.target + j) = lay.default_pos[j] as f32;
                    for k in 0..=servo_gpu::MAX_LAG {
                        *s.add(svl.ring + k * nj + j) = lay.default_pos[j] as f32;
                    }
                }
            }
        }
    }
}
