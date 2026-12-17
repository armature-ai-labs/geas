// Phase 1c check: the full GPU physics step (contacts, limits, dof friction, Newton solver,
// integration) vs MuJoCo C mj_step, then a standing test and speed.
//
//   full_check [--model scene_walk.xml] [--variant raw|geas|both] [--check 1024]
//              [--worlds 1024,4096,16384] [--nsub 4] [--msl out.metal]
//              [--v4 (default) | --fused | --split | --single]
//
// 1. One step from random states near the floor (skipping worlds with unsupported self-collision
//    contacts in MuJoCo): qpos, qvel and the next warmstart.
// 2. Drop test: every world starts from the default pose a little above the floor, holding it with
//    the position servos (raw) or zero torque (geas), and runs 500 steps on both sides; reports the
//    median drift (contact dynamics is chaotic, so this is a sanity check, not a tolerance).
// 3. Speed: physics steps per second from the state the drop test ends in, GPU vs mj_step on all CPU cores.

use geas_gpu::coll::ConTables;
use geas_gpu::metal::{slice, slice_mut, Dispatch, Gpu};
use geas_gpu::model::{Model, Tables, JNT_FREE};
use geas_gpu::msl_cons;
use mujoco_rs::mujoco_c::*;
use rayon::prelude::*;
use std::time::Instant;

struct Data(*mut mjData);
unsafe impl Send for Data {}
unsafe impl Sync for Data {}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn uni(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
}

fn arg(args: &[String], key: &str, default: &str) -> String {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| default.into())
}

const SOLREF_FRICTION: [f64; 2] = [-5.0e4, -2.0e2];
const SOLIMP_FRICTION: [f64; 5] = [0.99, 0.9999, 0.001, 0.5, 2.0];

/// geas-core walking env edits that matter for constraints.
fn to_geas(m: &mut mjModel, feet: &[i32]) {
    m.opt.integrator = mjtIntegrator::mjINT_IMPLICITFAST as i32;
    m.opt.timestep = 0.005;
    // geas-core walking env solver options (load_and_prepare).
    m.opt.iterations = 10;
    m.opt.ls_iterations = 20;
    m.opt.tolerance = 1e-8;
    m.opt.ls_tolerance = 0.01;
    unsafe {
        for a in 0..m.nu as usize {
            *m.actuator_gaintype.add(a) = 0;
            *m.actuator_biastype.add(a) = 0;
            for k in 0..10 {
                *m.actuator_gainprm.add(10 * a + k) = if k == 0 { 1.0 } else { 0.0 };
                *m.actuator_biasprm.add(10 * a + k) = 0.0;
            }
            *m.actuator_ctrllimited.add(a) = false;
            *m.actuator_forcelimited.add(a) = true;
            *m.actuator_forcerange.add(2 * a) = -1.5;
            *m.actuator_forcerange.add(2 * a + 1) = 1.5;
        }
        for &g in feet {
            *m.geom_priority.add(g as usize) = 1;
            *m.geom_condim.add(g as usize) = 3;
        }
        for d in 0..m.nv as usize {
            let j = *m.dof_jntid.add(d) as usize;
            if *m.jnt_type.add(j) == 3 {
                for k in 0..2 {
                    *m.dof_solref.add(2 * d + k) = SOLREF_FRICTION[k];
                }
                for k in 0..5 {
                    *m.dof_solimp.add(5 * d + k) = SOLIMP_FRICTION[k];
                }
            }
        }
    }
}

fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

pub fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = env!("CARGO_MANIFEST_DIR").to_string() + "/../..";
    let model_path = arg(
        &args,
        "--model",
        &(root + "/third_party/microduck-replica/software/training/src/mjlab_microduck/robot/microduck/scene_walk.xml"),
    );
    let n: usize = arg(&args, "--check", "1024").parse().unwrap();
    let zr: Vec<f64> = arg(&args, "--z", "0,0.3").split(',').map(|x| x.parse().unwrap()).collect();
    let variants: Vec<String> = match arg(&args, "--variant", "both").as_str() {
        "both" => vec!["raw".into(), "geas".into()],
        v => vec![v.into()],
    };
    let mut all_pass = true;
    for v in &variants {
        let mut model = Model::load(&model_path).expect("model");
        let probe = ConTables::from_model(model.raw()).expect("constraints");
        let feet: Vec<i32> = probe.pairs.iter().filter(|p| p.kind == geas_gpu::coll::KIND_PLANE_MESH).map(|p| p.mesh_geom).collect();
        if v == "geas" {
            to_geas(model.raw_mut(), &feet);
        }
        let t = Tables::from_model(model.raw()).expect("model tables");
        let c = ConTables::from_model(model.raw()).expect("constraint tables");
        let split = args.iter().any(|a| a == "--split");
        // Step kernels: --v4 (default: front kernel + 4 KB solver kernel), --fused (one kernel),
        // --split (pre kernel with stored Jacobian rows + solver kernel), --single (first full step).
        let single = args.iter().any(|a| a == "--single");
        let v4 = args.iter().any(|a| a == "--v4")
            || !(single || split || args.iter().any(|a| a == "--fused"));
        let fused = args.iter().any(|a| a == "--fused") || v4;
        let mut src = if split {
            msl_cons::generate_split(&t, &c)
        } else if fused {
            msl_cons::generate_fused(&t, &c)
        } else {
            msl_cons::generate_solve(&t, &c)
        };
        if args.iter().any(|a| a == "--msl-in") {
            src = std::fs::read_to_string(arg(&args, "--msl-in", "kernel.metal")).unwrap();
        }
        if args.iter().any(|a| a == "--msl") {
            std::fs::write(arg(&args, "--msl", "solve.metal"), &src).unwrap();
        }
        let kernels: Vec<&str> = if split { vec![msl_cons::KERNEL_PRE, msl_cons::KERNEL_POST] } else if v4 { vec![msl_cons::KERNEL_FA, msl_cons::KERNEL_FB] } else if fused { vec![msl_cons::KERNEL_STEP_F] } else { vec![msl_cons::KERNEL_STEP_C] };
        // GEAS_POST_TEAM: generate the solver kernel with its own lanes per world (1 = a thread
        // per world), compiled from a second source.
        let post_team = std::env::var("GEAS_POST_TEAM").ok();
        let gpu_r = match (&post_team, split) {
            (Some(pt), true) => {
                let keep = std::env::var("GEAS_TEAM").ok();
                unsafe { std::env::set_var("GEAS_TEAM", pt) };
                let src_post = msl_cons::generate_split(&t, &c);
                match keep {
                    Some(k) => unsafe { std::env::set_var("GEAS_TEAM", k) },
                    None => unsafe { std::env::remove_var("GEAS_TEAM") },
                }
                Gpu::with_kernel_sources(&[(&src, kernels[0]), (&src_post, kernels[1])])
            }
            // v4 shape: the solver kernel is the same source compiled with FB = 1.
            // GEAS_FA_TEAM: lanes per world for the front kernel only (its source is generated again).
            _ if v4 => {
                let src_a = match std::env::var("GEAS_FA_TEAM").ok() {
                    Some(ft) if !args.iter().any(|a| a == "--msl-in") => {
                        let keep = std::env::var("GEAS_TEAM").ok();
                        unsafe { std::env::set_var("GEAS_TEAM", &ft) };
                        let s2 = msl_cons::generate_fused(&t, &c);
                        match keep {
                            Some(k) => unsafe { std::env::set_var("GEAS_TEAM", k) },
                            None => unsafe { std::env::remove_var("GEAS_TEAM") },
                        }
                        s2
                    }
                    _ => src.clone(),
                };
                // Solver kernel layout, chosen by occupancy: threadgroup memory is allocated in 2 KB
                // steps, so pick the layout in the smallest bracket; on a tie prefer rows in
                // threadgroup memory (plain), then the squeezed layout (F_TGSQ), then rows in device
                // memory (F_TGROWS 0). GEAS_FB_LAYOUT=0/1/2 forces device / plain / squeezed.
                // GEAS_JV_CONTACT=1: J x one lane per contact in the solver kernel (a per-robot
                // choice: humanoid +3 to +7%, microDuck -5%, 16 Dec 2026).
                // Solver start: MuJoCo Warp's (F_MJW, the default: warmstart qacc as is, Hessian
                // straight away) or MuJoCo C's (best of warmstart and qacc_smooth, M-only
                // certificate) with --mjc-start or GEAS_MJW=0.
                let mjc = args.iter().any(|a| a == "--mjc-start") || std::env::var("GEAS_MJW").map(|x| x == "0").unwrap_or(false);
                let mjw = if mjc { "" } else { "#define F_MJW 1\n" };
                let jvc = if std::env::var("GEAS_JV_CONTACT").map(|x| x == "1").unwrap_or(false) { "#define F_JV_CONTACT 1\n" } else { "" };
                let build = |mode: u8| Gpu::with_kernel_sources(&[
                    (&format!("#define FA 1\n{mjw}{src_a}"), kernels[0]),
                    (&format!("#define FB 1\n{mjw}{}{}{src}", jvc, ["#define F_TGROWS 0\n", "", "#define F_TGSQ 1\n"][mode as usize]), kernels[1]),
                ]);
                let forced: Option<u8> = std::env::var("GEAS_FB_LAYOUT").ok().and_then(|x| x.parse().ok()).filter(|m| *m <= 2);
                if let Some(m) = forced { build(m) } else {
                    let mut best: Option<(usize, Gpu)> = None;
                    let mut err = None;
                    for mode in [1u8, 2, 0] {
                        match build(mode) {
                            Ok(g) => {
                                let br = g.info_of(1).2.div_ceil(2048);
                                if best.as_ref().map(|(b, _)| br < *b).unwrap_or(true) { best = Some((br, g)); }
                                if br <= 2 { break; }   // 4 KB: nothing smaller to find
                            }
                            Err(e) => err = Some(e),
                        }
                    }
                    best.map(|(_, g)| g).ok_or_else(|| err.unwrap_or_default())
                }
            }
            _ => Gpu::with_kernels(&src, &kernels),
        };
        let gpu = match gpu_r {
            Ok(g) => g,
            Err(e) => {
                println!("SKIP: {e}");
                return;
            }
        };
        for (i, k) in kernels.iter().enumerate() {
            println!("[{v}] kernel {k}: max threads per threadgroup, SIMD width, threadgroup memory = {:?}", gpu.info_of(i));
        }
        if args.iter().any(|a| a == "--info-only") {
            continue;
        }
        let (nq, nv, np) = (t.nq, t.nv, c.pairs.len());
        let np1 = np.max(1);
        let _efs = nv + 8;
        println!(
            "[{v}] {} collision pairs, {} unsupported pairs {:?}, up to {} rows per world, mesh data {} KB",
            np,
            c.unsupported.len(),
            c.unsupported,
            c.nefc_max,
            (c.mesh.ints.len() + c.mesh.floats.len()) * 4 / 1024
        );

        // Random states near the floor.
        let mut r = Rng(12345);
        let nu = t.nu;
        let (mut qpos, mut qvel, mut dofp, mut pairf, mut ctrl) = (vec![0f64; n * nq], vec![0f64; n * nv], vec![0f64; n * 3 * nv], vec![0f64; n * np1], vec![0f64; n * nu]);
        for w in 0..n {
            let mut one = t.qpos0.clone();
            for j in 0..t.njnt {
                let a = t.jnt_qposadr[j] as usize;
                if t.jnt_type[j] == JNT_FREE {
                    one[a] = r.uni(-0.2, 0.2);
                    one[a + 1] = r.uni(-0.2, 0.2);
                    one[a + 2] = r.uni(zr[0], zr[1]);
                    let ax = [r.uni(-1.0, 1.0), r.uni(-1.0, 1.0), r.uni(-1.0, 1.0)];
                    let nrm = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt().max(1e-9);
                    let ang = if r.next() < 0.75 { r.uni(0.0, 0.6) } else { r.uni(0.0, 3.1) };
                    let dq = [(ang / 2.0).cos(), ax[0] / nrm * (ang / 2.0).sin(), ax[1] / nrm * (ang / 2.0).sin(), ax[2] / nrm * (ang / 2.0).sin()];
                    let q0 = [one[a + 3], one[a + 4], one[a + 5], one[a + 6]];
                    let q = qmul(dq, q0);
                    one[a + 3..a + 7].copy_from_slice(&q);
                } else {
                    one[a] += r.uni(-0.9, 0.9);
                }
            }
            qpos[w * nq..(w + 1) * nq].copy_from_slice(&one);
            for i in 0..nv {
                qvel[w * nv + i] = r.uni(-1.0, 1.0);
                dofp[w * 3 * nv + i] = t.dof_damping[i];
                dofp[w * 3 * nv + nv + i] = t.dof_armature[i];
                let hinge = t.jnt_type[t.dof_jnt[i] as usize] == 3;
                dofp[w * 3 * nv + 2 * nv + i] = if hinge && r.next() < 0.9 { r.uni(0.005, 0.08) } else { 0.0 };
            }
            for a in 0..nu {
                ctrl[w * nu + a] = if t.act_ctrllimited[a] != 0 {
                    r.uni(t.act_ctrlrange[2 * a], t.act_ctrlrange[2 * a + 1])
                } else {
                    r.uni(-2.0, 2.0)
                };
            }
            for p in 0..np {
                pairf[w * np1 + p] = if v == "geas" && c.pairs[p].mesh_decides_friction { r.uni(0.4, 1.3) } else { c.pairs[p].friction[0] };
            }
        }

        let up = |x: &[f64]| {
            let b = gpu.buffer(x.len());
            slice_mut(&b, x.len()).iter_mut().zip(x).for_each(|(d, s)| *d = *s as f32);
            b
        };
        let sol_stride = 2 * nv * nv + nv * 10 + 8 * c.nefc_max + 4 * nv * nv;
        let bmi = gpu.buffer(c.mesh.ints.len().max(1));
        slice_mut(&bmi, c.mesh.ints.len()).iter_mut().zip(&c.mesh.ints).for_each(|(d, s)| *d = f32::from_bits(*s as u32));
        let bmf = gpu.buffer(c.mesh.floats.len().max(1));
        slice_mut(&bmf, c.mesh.floats.len()).copy_from_slice(&c.mesh.floats);
        let binfo = gpu.buffer(65536);
        let run = |nw: usize, nsub: usize, bq: &geas_gpu::metal::Buffer, bv: &geas_gpu::metal::Buffer, bc: &geas_gpu::metal::Buffer,
                   bd: &geas_gpu::metal::Buffer, bp: &geas_gpu::metal::Buffer, bws: &geas_gpu::metal::Buffer,
                   befc: &geas_gpu::metal::Buffer, bsol: &geas_gpu::metal::Buffer, bout: &geas_gpu::metal::Buffer| {
            if split {
                let mut steps = Vec::new();
                let only = std::env::var("GEAS_SPLIT_ONLY").unwrap_or_default();
                for _ in 0..nsub {
                    if only != "post" { steps.push(Dispatch { kernel: 0, buffers: vec![bq, bv, bc, bd, bp, befc, bsol, &binfo, &bmi, &bmf], uints: vec![nw as u32], groups: nw }); }
                    if only != "pre" { steps.push(Dispatch { kernel: 1, buffers: vec![bq, bv, bws, befc, bsol, &binfo, bout], uints: vec![nw as u32], groups: nw }); }
                }
                gpu.run_seq(&steps, geas_gpu::msl::LANES)
            } else if v4 {
                let mut steps = Vec::new();
                let only = std::env::var("GEAS_SPLIT_ONLY").unwrap_or_default();
                let bufs = vec![bq, bv, bc, bd, bp, bws, befc, bsol, bout, &bmi, &bmf];
                for _ in 0..nsub {
                    if only != "post" { steps.push(Dispatch { kernel: 0, buffers: bufs.clone(), uints: vec![nw as u32, 1], groups: nw }); }
                    if only != "pre" { steps.push(Dispatch { kernel: 1, buffers: bufs.clone(), uints: vec![nw as u32, 1], groups: nw }); }
                }
                gpu.run_seq(&steps, geas_gpu::msl::LANES)
            } else {
                gpu.run(&[bq, bv, bc, bd, bp, bws, befc, bsol, bout, &bmi, &bmf], &[nw as u32, nsub as u32], nw, geas_gpu::msl::LANES)
            }
        };
        let m = model.0;
        let set_world = |d: *mut mjData, w: usize, q: &[f64], qv: &[f64], ws: &[f64]| unsafe {
            for i in 0..nv {
                *(*m).dof_frictionloss.add(i) = dofp[w * 3 * nv + 2 * nv + i];
                *(*m).dof_armature.add(i) = dofp[w * 3 * nv + nv + i];
                *(*m).dof_damping.add(i) = dofp[w * 3 * nv + i];
            }
            for p in 0..np {
                if c.pairs[p].mesh_decides_friction {
                    *(*m).geom_friction.add(3 * c.pairs[p].mesh_geom as usize) = pairf[w * np1 + p];
                }
            }
            for k in 0..nq {
                *(*d).qpos.add(k) = q[w * nq + k];
            }
            for i in 0..nv {
                *(*d).qvel.add(i) = qv[w * nv + i];
                *(*d).qacc_warmstart.add(i) = ws[w * nv + i];
            }
            for a in 0..nu {
                *(*d).ctrl.add(a) = ctrl[w * nu + a];
            }
        };

        // ---- 1. one step from random states ----
        let d = unsafe { mj_makeData(m) };
        let zeros = vec![0f64; n * nv];
        let (bq, bv, bc, bd, bp, bws) = (up(&qpos), up(&qvel), up(&ctrl), up(&dofp), up(&pairf), up(&zeros));
        let (befc, bsol, bout) = (gpu.buffer(n * c.nefc_max * (nv + 8)), gpu.buffer(n * sol_stride), gpu.buffer(34 * n));
        run(n, 1, &bq, &bv, &bc, &bd, &bp, &bws, &befc, &bsol, &bout);
        let (gq, gv, gw) = (slice(&bq, n * nq), slice(&bv, n * nv), slice(&bws, n * nv));
        let (mut eq, mut evv, mut ew, mut cmp, mut nskip) = (Vec::new(), Vec::new(), Vec::new(), 0, 0);
        for w in 0..n {
            unsafe {
                set_world(d, w, &qpos, &qvel, &zeros);
                mj_forward(m, d);
                let dd = &*d;
                let unsupported = (0..dd.ncon as usize).any(|i| {
                    let con = &*dd.contact.add(i);
                    !c.pairs.iter().any(|p| p.plane_geom == con.geom[0] && p.mesh_geom == con.geom[1])
                });
                if unsupported {
                    nskip += 1;
                    continue;
                }
                cmp += 1;
                mj_step(m, d);
                let mut e = 0f64;
                for k in 0..nq {
                    e = e.max((*dd.qpos.add(k) - gq[w * nq + k] as f64).abs());
                }
                eq.push(e);
                let sv = (0..nv).fold(1.0f64, |a, i| a.max((*dd.qvel.add(i)).abs()));
                evv.push((0..nv).fold(0f64, |a, i| a.max((*dd.qvel.add(i) - gv[w * nv + i] as f64).abs() / sv)));
                let sw = (0..nv).fold(1.0f64, |a, i| a.max((*dd.qacc_warmstart.add(i)).abs()));
                ew.push((0..nv).fold(0f64, |a, i| a.max((*dd.qacc_warmstart.add(i) - gw[w * nv + i] as f64).abs() / sw)));
            }
        }
        for x in [&mut eq, &mut evv, &mut ew] {
            x.sort_by(|a, b| a.partial_cmp(b).unwrap());
        }
        let q = |v: &Vec<f64>, f: f64| v[((v.len() as f64 - 1.0) * f) as usize];
        println!("[{v}] one step, {cmp} worlds ({nskip} skipped):");
        println!("  qpos error median {:.2e}, p99 {:.2e}, max {:.2e}", q(&eq, 0.5), q(&eq, 0.99), q(&eq, 1.0));
        println!("  qvel error (relative) median {:.2e}, p99 {:.2e}, max {:.2e}", q(&evv, 0.5), q(&evv, 0.99), q(&evv, 1.0));
        println!("  next warmstart (qacc) error (relative) median {:.2e}, p99 {:.2e}", q(&ew, 0.5), q(&ew, 0.99));
        let pass = q(&eq, 0.99) < 1e-5 && q(&evv, 0.99) < 1e-3;

        // ---- 2. standing ----
        let ns = 256usize;
        let mut sq = vec![0f64; ns * nq];
        let mut sctrl = vec![0f64; ns * nu];
        for w in 0..ns {
            let mut one = t.qpos0.clone();
            if t.jnt_type[0] == JNT_FREE {
                one[2] += 0.01;
            }
            sq[w * nq..(w + 1) * nq].copy_from_slice(&one);
            for a in 0..nu {
                // Position servos hold the default pose; torque motors get zero.
                let j = (0..t.nv).find(|&i| t.dof_act[i] == a as i32).map(|i| t.dof_jnt[i] as usize).unwrap();
                sctrl[w * nu + a] = if t.act_bias[3 * a + 1] != 0.0 { t.qpos0[t.jnt_qposadr[j] as usize] } else { 0.0 };
            }
        }
        let sv = vec![0f64; ns * nv];
        let ctrl_backup = ctrl.clone();
        let _ = ctrl_backup;
        let (bq, bv, bc, bd, bp, bws) = (up(&sq), up(&sv), up(&sctrl), up(&dofp[..ns * 3 * nv]), up(&pairf[..ns * np1]), up(&sv));
        let (befc, bsol, bout) = (gpu.buffer(ns * c.nefc_max * (nv + 8)), gpu.buffer(ns * sol_stride), gpu.buffer(34 * ns));
        let steps = 500usize;
        for _ in 0..steps / 4 {
            run(ns, 4, &bq, &bv, &bc, &bd, &bp, &bws, &befc, &bsol, &bout);
        }
        let gq = slice(&bq, ns * nq);
        let mut drift = Vec::new();
        let mut zg = Vec::new();
        let mut zc = Vec::new();
        let (mut cpu_q0, mut cpu_v0, mut cpu_w0) = (Vec::new(), Vec::new(), Vec::new());
        for w in 0..ns {
            unsafe {
                for k in 0..nq {
                    *(*d).qpos.add(k) = sq[w * nq + k];
                }
                for i in 0..nv {
                    *(*d).qvel.add(i) = 0.0;
                    *(*d).qacc_warmstart.add(i) = 0.0;
                    *(*(m)).dof_frictionloss.add(i) = dofp[w * 3 * nv + 2 * nv + i];
                    *(*(m)).dof_armature.add(i) = dofp[w * 3 * nv + nv + i];
                    *(*(m)).dof_damping.add(i) = dofp[w * 3 * nv + i];
                }
                for p in 0..np {
                    if c.pairs[p].mesh_decides_friction {
                        *(*m).geom_friction.add(3 * c.pairs[p].mesh_geom as usize) = pairf[w * np1 + p];
                    }
                }
                for a in 0..nu {
                    *(*d).ctrl.add(a) = sctrl[w * nu + a];
                }
                for _ in 0..steps {
                    mj_step(m, d);
                }
                let mut e = 0f64;
                for k in 0..3 {
                    e = e.max((*(*d).qpos.add(k) - gq[w * nq + k] as f64).abs());
                }
                drift.push(e);
                if w == 0 {
                    cpu_q0 = (0..nq).map(|k| *(*d).qpos.add(k)).collect();
                    cpu_v0 = (0..nv).map(|k| *(*d).qvel.add(k)).collect();
                    cpu_w0 = (0..nv).map(|k| *(*d).qacc_warmstart.add(k)).collect();
                }
                zc.push(*(*d).qpos.add(2));
                zg.push(gq[w * nq + 2] as f64);
            }
        }
        drift.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = |v: &Vec<f64>| v.iter().sum::<f64>() / v.len() as f64;
        println!("[{v}] drop test (default pose 1 cm up, servos holding it; only the feet collide with the floor in this scene), {ns} worlds x {steps} steps: root position difference GPU vs MuJoCo median {:.2e} m, max {:.2e} m; root height MuJoCo {:.4} m, GPU {:.4} m",
                 q(&drift, 0.5), q(&drift, 1.0), mean(&zc), mean(&zg));

        // ---- 3. speed from the standing state ----
        let worlds: Vec<usize> = arg(&args, "--worlds", "1024,4096,16384").split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
        let nsub: usize = arg(&args, "--nsub", "4").parse().unwrap();
        if !worlds.is_empty() {
            // MuJoCo's state of world 0 after the drop test, replicated: the same start for every
            // build (the GPU's own end state varies with rounding, and a falling humanoid is chaotic).
            let (mut st_q, mut st_v, mut st_w) = (cpu_q0.clone(), cpu_v0.clone(), cpu_w0.clone());
            // GEAS_SPEED_START=default: start from the model's default pose at rest (as mujoco_warp's
            // bench does: the robot falls during the timed run); report the total over all launches.
            let from_default = std::env::var("GEAS_SPEED_START").as_deref() == Ok("default");
            if from_default {
                st_q = t.qpos0.clone();
                st_v = vec![0.0; nv];
                st_w = vec![0.0; nv];
            }
            println!("[{v}] speed from MuJoCo's state after the drop test, {nsub} sub-steps per launch, median of 10:");
            println!("{:>8} {:>14} {:>14} {:>8}", "worlds", "GPU steps/s", "CPU steps/s", "GPU/CPU");
            for &nw in &worlds {
                let rep = |x: &[f64], k: usize| (0..nw).flat_map(|_| x[..k].to_vec()).collect::<Vec<f64>>();
                let (aq, av, aw) = (rep(&st_q, nq), rep(&st_v, nv), rep(&st_w, nv));
                let (bq, bv, bc, bd, bp, bws) = (up(&aq), up(&av), up(&rep(&sctrl, nu)), up(&rep(&dofp, 3 * nv)), up(&rep(&pairf, np1)), up(&aw));
                let (befc, bsol, bout) = (gpu.buffer(nw * c.nefc_max * (nv + 8)), gpu.buffer(nw * sol_stride), gpu.buffer(34 * nw));
                let mut times = Vec::new();
                // Profiling the post kernel alone: fill rows and solver inputs with one full step first.
                if std::env::var("GEAS_SPLIT_ONLY").as_deref() == Ok("post") {
                    unsafe { std::env::remove_var("GEAS_SPLIT_ONLY") };
                    run(nw, 1, &bq, &bv, &bc, &bd, &bp, &bws, &befc, &bsol, &bout);
                    unsafe { std::env::set_var("GEAS_SPLIT_ONLY", "post") };
                }
                let reps: usize = std::env::var("GEAS_BENCH_REPS").ok().and_then(|x| x.parse().ok()).unwrap_or(13);
                for i in 0..reps {
                    let s = Instant::now();
                    run(nw, nsub, &bq, &bv, &bc, &bd, &bp, &bws, &befc, &bsol, &bout);
                    if i >= 3 {
                        times.push(s.elapsed().as_secs_f64());
                    }
                }
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                // GEAS_BENCH_MIN=1: best launch instead of the median (less noise from other GPU users).
                let pick = if std::env::var("GEAS_BENCH_MIN").is_ok() { times[0] } else { times[times.len() / 2] };
                let g = if from_default {
                    (nw * nsub * times.len()) as f64 / times.iter().sum::<f64>()
                } else {
                    (nw * nsub) as f64 / pick
                };
                let nefc_mean = slice(&bout, 2 * nw).chunks(2).map(|x| x[0] as f64).sum::<f64>() / nw as f64;
                let iter_mean = slice(&bout, 2 * nw).chunks(2).map(|x| x[1] as f64).sum::<f64>() / nw as f64;
                // CPU: same state in every world, model defaults of world 0.
                unsafe {
                    for i in 0..nv {
                        *(*m).dof_frictionloss.add(i) = dofp[2 * nv + i];
                        *(*m).dof_armature.add(i) = dofp[nv + i];
                        *(*m).dof_damping.add(i) = dofp[i];
                    }
                }
                let datas: Vec<Data> = (0..nw).map(|_| Data(unsafe { mj_makeData(m) })).collect();
                let reset = |datas: &Vec<Data>| {
                    datas.par_iter().for_each(|dd| unsafe {
                        for k in 0..nq {
                            *(*dd.0).qpos.add(k) = st_q[k];
                        }
                        for i in 0..nv {
                            *(*dd.0).qvel.add(i) = st_v[i];
                            *(*dd.0).qacc_warmstart.add(i) = st_w[i];
                        }
                        for a in 0..nu {
                            *(*dd.0).ctrl.add(a) = sctrl[a];
                        }
                    })
                };
                let mp = &model;
                let mut ct = Vec::new();
                for i in 0..6 {
                    reset(&datas);
                    let s = Instant::now();
                    datas.par_iter().for_each(|dd| unsafe {
                        for _ in 0..nsub {
                            mj_step(mp.0, dd.0);
                        }
                    });
                    if i >= 1 {
                        ct.push(s.elapsed().as_secs_f64());
                    }
                }
                ct.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let cr = (nw * nsub) as f64 / ct[ct.len() / 2];
                let cpu_it = unsafe { (*datas[0].0).solver_niter[0] };
                for dd in datas {
                    unsafe { mj_deleteData(dd.0) };
                }
                println!("{nw:>8} {g:>14.0} {cr:>14.0} {:>7.1}x   (rows per world {nefc_mean:.1}, solver iterations GPU {iter_mean:.2}, MuJoCo {cpu_it})", g / cr);
            }
        }
        unsafe { mj_deleteData(d) };
        println!("  {}", if pass { "PASS" } else { "FAIL" });
        all_pass &= pass;
    }
    if !all_pass {
        std::process::exit(1);
    }
}
