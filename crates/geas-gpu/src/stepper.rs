//! GPU stepper for an env: the v4 two-kernel step (front kernel + solver kernel) for `nw` worlds
//! of one prepared MuJoCo model, with per-world state, controls, dof parameters and pair friction
//! in shared (unified) memory, so the host reads and writes them in place between launches.
//!
//! The kernels are built with F_AUX: after each step `aux()` holds, per world, the previous
//! substep's qfrc_bias, qfrc_actuator and qfrc_constraint without the dof friction rows (what the
//! BAM servo model reads from mjData on the CPU).

use mujoco_rs::mujoco_c::mjModel;

use crate::coll::ConTables;
use crate::metal::{slice, slice_mut, Buffer, Dispatch, Gpu};
use crate::model::Tables;
use crate::msl_cons;

/// An env kernel run before the physics in every substep (e.g. a servo model): Metal source
/// with kernel `kernel`, same buffers 0..10 as the physics kernels, its own per-world state
/// buffer at index 11 (`state_floats` per world) and `nworld` at 12. One thread per world:
/// the source defines LANES 1, TGS 1, WPG 32 and uses the usual `uint w` / `ushort lane` entry.
pub struct PreKernel<'a> {
    pub src: &'a str,
    pub kernel: &'a str,
    pub state_floats: usize,
}

/// Sensors the kernels export for an env's rewards (F_EXP), from each substep's start state.
#[derive(Clone, Debug, Default)]
pub struct EnvExports {
    /// Sites: (body, position in the body frame) -> world position and linear velocity.
    pub sites: Vec<(i32, [f64; 3])>,
    /// Bodies -> world angular velocity.
    pub bodies: Vec<i32>,
    /// Tree root body -> subtree angular momentum about its centre of mass.
    pub angmom_body: Option<i32>,
    /// Contact group of each collision pair (-1: none) and the number of groups ->
    /// per group: contact count, world force on the pair's second geom.
    pub group_of_pair: Vec<i32>,
    pub ngroups: usize,
}

impl EnvExports {
    /// Floats per world after the 3 x nv loads.
    pub fn floats(&self) -> usize {
        6 * self.sites.len()
            + 3 * self.bodies.len()
            + 3 * self.angmom_body.is_some() as usize
            + 4 * self.ngroups
            + 1
    }
    fn defines(&self, npairs: usize) -> String {
        let fl = |v: Vec<f64>| {
            if v.is_empty() {
                "0.0f".to_string()
            } else {
                v.iter()
                    .map(|x| format!("{:.9e}f", x))
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        };
        let it = |v: Vec<i32>| {
            if v.is_empty() {
                "0".to_string()
            } else {
                v.iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        };
        let mut gp = self.group_of_pair.clone();
        gp.resize(npairs.max(1), -1);
        format!(
            "#define F_EXP 1\n#define EXP_NSITE {}\n#define EXP_NBV {}\n#define EXP_AM {}\n#define EXP_AM_BODY {}\n#define EXP_NGRP {}\n\
             constant int EXP_SITE_BODY[{}] = {{ {} }};\nconstant float EXP_SITE_POS[{}] = {{ {} }};\n\
             constant int EXP_BV_BODY[{}] = {{ {} }};\nconstant int EXP_GRP_OF_PAIR[{}] = {{ {} }};\n",
            self.sites.len(),
            self.bodies.len(),
            self.angmom_body.is_some() as u8,
            self.angmom_body.unwrap_or(0),
            self.ngroups,
            self.sites.len().max(1),
            it(self.sites.iter().map(|s| s.0).collect()),
            3 * self.sites.len().max(1),
            fl(self.sites.iter().flat_map(|s| s.1).collect()),
            self.bodies.len().max(1),
            it(self.bodies.clone()),
            gp.len(),
            it(gp),
        )
    }
}

pub struct GpuStepper {
    gpu: Gpu,
    /// Floats per world in the loads/exports buffer (`aux`): 3 nv loads, then the exports.
    pub aux_stride: usize,
    /// Offset of the exports in a world's `aux` slice, and the export config.
    pub exports: Option<EnvExports>,
    /// Per-world floats of the pre-substep kernel's state (0: no pre-substep kernel).
    pub pre_state_floats: usize,
    pub nw: usize,
    pub nq: usize,
    pub nv: usize,
    pub nu: usize,
    /// Pair-friction slots per world (at least 1).
    pub np1: usize,
    /// For each collision pair: true when the per-world friction value is used (mesh geom decides).
    pub pair_mesh_decides: Vec<bool>,
    /// For each collision pair: the geom whose friction decides (when `pair_mesh_decides`).
    pub pair_mesh_geom: Vec<i32>,
    /// Model friction of each pair (used when the mesh does not decide).
    pub pair_friction: Vec<f64>,
    /// Solver-kernel layout chosen (0 rows in device memory, 1 plain, 2 squeezed) and its bytes.
    pub layout: (u8, usize),
    bq: Buffer,
    bv: Buffer,
    bc: Buffer,
    bd: Buffer,
    bp: Buffer,
    bws: Buffer,
    befc: Buffer,
    bsol: Buffer,
    bout: Buffer,
    bmi: Buffer,
    bmf: Buffer,
    bpre: Buffer,
    /// Bodies with per-world parameters (`body_params`), in slot order.
    pub dr_bodies: Vec<i32>,
    bbdr: Buffer,
    /// Mesh-mesh (self-collision) pairs and the index of their kernel (geas_mm), if any.
    pub nmm: usize,
    mm_kernel: Option<usize>,
}

// Metal devices, command queues and buffers are thread-safe; commands are only issued from the
// thread that calls `step`, and hosts write disjoint per-world ranges of the shared buffers.
unsafe impl Send for GpuStepper {}
unsafe impl Sync for GpuStepper {}

impl GpuStepper {
    /// Build the kernels for `m` (as prepared by the env: integrator, solver options, actuators,
    /// geom flags) and allocate `nw` worlds. State starts at qpos0 with zero velocity.
    pub fn new(m: &mjModel, nw: usize) -> Result<Self, String> {
        Self::with_pre(m, nw, None)
    }

    /// As `new`, plus a kernel run before the physics in every substep.
    pub fn with_pre(m: &mjModel, nw: usize, pre_kernel: Option<PreKernel>) -> Result<Self, String> {
        Self::build(m, nw, pre_kernel, None)
    }

    /// Floats per world in the loads/exports buffer for an export config.
    pub fn aux_stride_for(nv: usize, exports: Option<&EnvExports>) -> usize {
        3 * nv + exports.map(|e| e.floats()).unwrap_or(0)
    }

    /// Kernels with an optional pre-substep kernel and optional sensor exports.
    pub fn build(
        m: &mjModel,
        nw: usize,
        pre_kernel: Option<PreKernel>,
        exports: Option<EnvExports>,
    ) -> Result<Self, String> {
        Self::build_with(m, nw, pre_kernel, exports, &[])
    }

    /// As `build`, plus per-world parameters for the bodies in `dr_bodies` (inertial-frame
    /// position, mass, principal inertia; see `body_params`), for body randomisation.
    pub fn build_with(
        m: &mjModel,
        nw: usize,
        pre_kernel: Option<PreKernel>,
        exports: Option<EnvExports>,
        dr_bodies: &[i32],
    ) -> Result<Self, String> {
        let t = Tables::from_model(m)?;
        // Mesh-mesh pairs (self collisions) on by default; GEAS_GPU_SELFCOLL=0 leaves them out.
        let selfcoll = std::env::var("GEAS_GPU_SELFCOLL").map(|x| x != "0").unwrap_or(true);
        let c = ConTables::from_model_opts(m, selfcoll)?;
        let src = msl_cons::generate_fused(&t, &c);
        let mm_src = crate::msl_mm::generate(&t, &c);
        let mm_defs = if mm_src.is_some() { crate::msl_mm::fa_defines(&c) } else { String::new() };
        // MuJoCo C's solver start with GEAS_MJW=0; MuJoCo Warp's otherwise (as full_check).
        let mjw = if std::env::var("GEAS_MJW").map(|x| x == "0").unwrap_or(false) {
            ""
        } else {
            "#define F_MJW 1\n"
        };
        let c_npairs = c.pairs.len();
        let exp_defs = exports
            .as_ref()
            .map(|e| e.defines(c_npairs))
            .unwrap_or_default();
        let bdr_defs = if dr_bodies.is_empty() {
            String::new()
        } else {
            let mut slot = vec![-1i32; t.nbody];
            for (i, &b) in dr_bodies.iter().enumerate() {
                slot[b as usize] = i as i32;
            }
            format!(
                "#define BDR_N {}\nconstant int BDR_SLOT[{}] = {{ {} }};\n",
                dr_bodies.len(),
                t.nbody,
                slot.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")
            )
        };
        let pre = format!("#define F_AUX 1\n{mjw}{exp_defs}{bdr_defs}{mm_defs}");
        let pre_k = pre_kernel.as_ref();
        let mm_kernel = mm_src.as_ref().map(|_| 2 + pre_k.is_some() as usize);
        let build = |mode: u8| {
            let fa = format!("#define FA 1\n{pre}{src}");
            let fb = format!(
                "#define FB 1\n{pre}{}{src}",
                ["#define F_TGROWS 0\n", "", "#define F_TGSQ 1\n"][mode as usize]
            );
            let mut parts: Vec<(&str, &str)> =
                vec![(&fa, msl_cons::KERNEL_FA), (&fb, msl_cons::KERNEL_FB)];
            if let Some(k) = pre_k {
                parts.push((k.src, k.kernel));
            }
            if let Some(s) = mm_src.as_ref() {
                parts.push((s, crate::msl_mm::KERNEL_MM));
            }
            Gpu::with_kernel_sources(&parts)
        };
        // Solver-kernel layout in the smallest 2 KB threadgroup-memory bracket (tie: plain,
        // squeezed, rows in device memory), as full_check does.
        let mut best: Option<(usize, u8, usize, Gpu)> = None;
        let mut err = String::new();
        for mode in [1u8, 2, 0] {
            match build(mode) {
                Ok(g) => {
                    let bytes = g.info_of(1).2;
                    let br = bytes.div_ceil(2048);
                    if best.as_ref().map(|b| br < b.0).unwrap_or(true) {
                        best = Some((br, mode, bytes, g));
                    }
                    if br <= 2 {
                        break;
                    }
                }
                Err(e) => err = e,
            }
        }
        let (_, mode, bytes, gpu) = best.ok_or(err)?;
        let (nq, nv, nu) = (t.nq, t.nv, t.nu);
        let np1 = c.pairs.len().max(1);
        let up_f = |x: &[f32]| {
            let b = gpu.buffer(x.len().max(1));
            slice_mut(&b, x.len()).copy_from_slice(x);
            b
        };
        let mut q0 = vec![0f32; nw * nq];
        for w in 0..nw {
            for i in 0..nq {
                q0[w * nq + i] = t.qpos0[i] as f32;
            }
        }
        let mut dp = vec![0f32; nw * 3 * nv];
        for w in 0..nw {
            for i in 0..nv {
                dp[w * 3 * nv + i] = t.dof_damping[i] as f32;
                dp[w * 3 * nv + nv + i] = t.dof_armature[i] as f32;
            }
        }
        let mut pf = vec![0f32; nw * np1];
        for w in 0..nw {
            for (p, pr) in c.pairs.iter().enumerate() {
                pf[w * np1 + p] = pr.friction[0] as f32;
            }
        }
        let bmi = gpu.buffer(c.mesh.ints.len().max(1));
        slice_mut(&bmi, c.mesh.ints.len())
            .iter_mut()
            .zip(&c.mesh.ints)
            .for_each(|(d, s)| *d = f32::from_bits(*s as u32));
        let bmf = up_f(&c.mesh.floats);
        let psf = pre_kernel.as_ref().map(|k| k.state_floats).unwrap_or(0);
        let nbdr = dr_bodies.len();
        let mut bp0 = vec![0f32; (nw * 7 * nbdr).max(1)];
        for w in 0..nw {
            for (i, &b) in dr_bodies.iter().enumerate() {
                let (b, o) = (b as usize, (w * nbdr + i) * 7);
                for k in 0..3 {
                    bp0[o + k] = t.body_ipos[3 * b + k] as f32;
                    bp0[o + 4 + k] = t.body_inertia[3 * b + k] as f32;
                }
                bp0[o + 3] = t.body_mass[b] as f32;
            }
        }
        let aux_stride = Self::aux_stride_for(nv, exports.as_ref());
        let s = Self {
            aux_stride,
            exports,
            pre_state_floats: psf,
            bpre: gpu.buffer((nw * psf).max(1)),
            dr_bodies: dr_bodies.to_vec(),
            bbdr: up_f(&bp0),
            nw,
            nq,
            nv,
            nu,
            np1,
            pair_mesh_decides: c.pairs.iter().map(|p| p.mesh_decides_friction).collect(),
            // -1 for mesh-mesh pairs: they are not floor contacts (callers group foot pairs by geom).
            pair_mesh_geom: c
                .pairs
                .iter()
                .map(|p| if p.kind == crate::coll::KIND_MESH_MESH { -1 } else { p.mesh_geom })
                .collect(),
            pair_friction: c.pairs.iter().map(|p| p.friction[0]).collect(),
            layout: (mode, bytes),
            bq: up_f(&q0),
            bv: gpu.buffer(nw * nv),
            bc: gpu.buffer((nw * nu).max(1)),
            bd: up_f(&dp),
            bp: up_f(&pf),
            bws: gpu.buffer(nw * nv),
            befc: gpu.buffer(nw * c.nefc_max * (nv + 8)),
            bsol: gpu.buffer(nw * aux_stride),
            bout: gpu.buffer(
                (crate::msl_mm::MM_BASE + c.nmm * crate::msl_mm::MM_STRIDE) * nw,
            ),
            bmi,
            bmf,
            nmm: if mm_kernel.is_some() { c.nmm } else { 0 },
            mm_kernel,
            gpu,
        };
        s.zero(&s.bv, nw * nv);
        s.zero(&s.bws, nw * nv);
        s.zero(&s.bc, nw * nu);
        s.zero(&s.bsol, nw * aux_stride);
        Ok(s)
    }

    fn zero(&self, b: &Buffer, n: usize) {
        slice_mut(b, n).iter_mut().for_each(|x| *x = 0.0);
    }

    /// Step every world by `nsub` substeps (front kernel then solver kernel per substep).
    /// Returns GPU time in seconds.
    pub fn step(&self, nsub: usize) -> f64 {
        let bufs: Vec<&Buffer> = vec![
            &self.bq, &self.bv, &self.bc, &self.bd, &self.bp, &self.bws, &self.befc, &self.bsol,
            &self.bout, &self.bmi, &self.bmf,
        ];
        let mut pbufs = bufs.clone();
        pbufs.push(&self.bpre);
        let mut fbufs = bufs.clone();
        fbufs.push(&self.bbdr);
        let mut steps = Vec::with_capacity(3 * nsub);
        for _ in 0..nsub {
            if self.pre_state_floats > 0 {
                steps.push(Dispatch {
                    kernel: 2,
                    buffers: pbufs.clone(),
                    uints: vec![self.nw as u32],
                    groups: self.nw,
                });
            }
            if let Some(k) = self.mm_kernel {
                steps.push(Dispatch {
                    kernel: k,
                    buffers: bufs.clone(),
                    uints: vec![self.nw as u32],
                    groups: self.nw,
                });
            }
            steps.push(Dispatch {
                kernel: 0,
                buffers: if self.dr_bodies.is_empty() { bufs.clone() } else { fbufs.clone() },
                uints: vec![self.nw as u32, 1],
                groups: self.nw,
            });
            steps.push(Dispatch {
                kernel: 1,
                buffers: bufs.clone(),
                uints: vec![self.nw as u32, 1],
                groups: self.nw,
            });
        }
        self.gpu.run_seq(&steps, crate::msl::LANES)
    }

    /// Run only the pre-substep kernel once (for checks against a CPU reference).
    pub fn run_pre_only(&self) -> f64 {
        assert!(self.pre_state_floats > 0, "no pre-substep kernel");
        let mut bufs: Vec<&Buffer> = vec![
            &self.bq, &self.bv, &self.bc, &self.bd, &self.bp, &self.bws, &self.befc, &self.bsol,
            &self.bout, &self.bmi, &self.bmf,
        ];
        bufs.push(&self.bpre);
        self.gpu.run_seq(
            &[Dispatch {
                kernel: 2,
                buffers: bufs,
                uints: vec![self.nw as u32],
                groups: self.nw,
            }],
            crate::msl::LANES,
        )
    }

    /// The pre-substep kernel's state, nw x `pre_state_floats`.
    #[allow(clippy::mut_from_ref)]
    pub fn pre_state(&self) -> &mut [f32] {
        slice_mut(&self.bpre, self.nw * self.pre_state_floats)
    }

    /// Previous-substep loads (see `aux`), writable: set them for worlds that were just reset.
    #[allow(clippy::mut_from_ref)]
    pub fn aux_mut(&self) -> &mut [f32] {
        slice_mut(&self.bsol, self.nw * self.aux_stride)
    }

    /// qpos, nw x nq.
    #[allow(clippy::mut_from_ref)]
    pub fn qpos(&self) -> &mut [f32] {
        slice_mut(&self.bq, self.nw * self.nq)
    }
    /// qvel, nw x nv.
    #[allow(clippy::mut_from_ref)]
    pub fn qvel(&self) -> &mut [f32] {
        slice_mut(&self.bv, self.nw * self.nv)
    }
    /// Solver warmstart (last qacc), nw x nv. Zero it when a world is reset.
    #[allow(clippy::mut_from_ref)]
    pub fn qacc_warm(&self) -> &mut [f32] {
        slice_mut(&self.bws, self.nw * self.nv)
    }
    /// ctrl, nw x nu.
    #[allow(clippy::mut_from_ref)]
    pub fn ctrl(&self) -> &mut [f32] {
        slice_mut(&self.bc, self.nw * self.nu)
    }
    /// Per world: damping[nv], armature[nv], frictionloss[nv].
    #[allow(clippy::mut_from_ref)]
    pub fn dofp(&self) -> &mut [f32] {
        slice_mut(&self.bd, self.nw * 3 * self.nv)
    }
    /// Per world, per body in `dr_bodies`: inertial-frame position (3), mass, principal inertia (3).
    #[allow(clippy::mut_from_ref)]
    pub fn body_params(&self) -> &mut [f32] {
        slice_mut(&self.bbdr, self.nw * 7 * self.dr_bodies.len())
    }
    /// Per world, per collision pair: sliding friction (used where the mesh geom decides).
    #[allow(clippy::mut_from_ref)]
    pub fn pair_frictions(&self) -> &mut [f32] {
        slice_mut(&self.bp, self.nw * self.np1)
    }
    /// Per world (stride `aux_stride`): qfrc_bias[nv], qfrc_actuator[nv], qfrc_constraint without
    /// dof friction[nv] from the last substep, then the sensor exports (see `EnvExports`).
    pub fn aux(&self) -> &[f32] {
        slice(&self.bsol, self.nw * self.aux_stride)
    }
    /// Mesh-mesh contacts geas_mm computed at the last substep's start, per world `nmm` slots of
    /// MM_STRIDE floats (count, then per contact pos 3, normal 3, dist).
    pub fn mm_contacts(&self) -> &[f32] {
        let base = crate::msl_mm::MM_BASE * self.nw;
        &slice(&self.bout, base + self.nmm * crate::msl_mm::MM_STRIDE * self.nw)[base..]
    }
    /// Per world: (constraint rows, Newton iterations) of the last substep.
    pub fn rows_iters(&self, w: usize) -> (f32, f32) {
        let o = slice(&self.bout, 2 * self.nw);
        (o[2 * w], o[2 * w + 1])
    }
}
