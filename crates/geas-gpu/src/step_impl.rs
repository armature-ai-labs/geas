// Phase 1a check and speed reading for the contact-free GPU physics step (`geas_step`).
//
//   step_check [--model scene.xml] [--variant raw|geas|both] [--check 256] [--worlds 1024,4096,16384]
//              [--nsub 4] [--msl out.metal]
//
// Variants: `raw` runs the model as loaded; `geas` converts it the way geas-core's walking env does
// (implicitfast, dt 0.005, actuators become torque motors with a force limit) and randomises dof
// damping and armature per world, like the env's domain randomisation.
//
// 1. L0 against MuJoCo C (float64), constraints disabled on the CPU side (the GPU step has none
//    yet): qfrc_bias, qfrc_smooth and qacc_smooth after mj_forward, then qpos and qvel after one
//    mj_step, on random states. Then 10- and 100-step trajectories, reported (float32 drift).
// 2. Speed: physics steps per second, GPU vs mj_step on all CPU cores, constraints disabled on both.

use std::time::Instant;

use geas_gpu::metal::{slice, slice_mut, Gpu};
use geas_gpu::model::{Model, Tables, JNT_FREE};
use geas_gpu::msl;
use mujoco_rs::mujoco_c::*;
use rayon::prelude::*;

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

/// The geas-core walking env's model edits that matter without contacts.
fn to_geas(m: &mut mjModel, force_limit: f64) {
    m.opt.integrator = mjtIntegrator::mjINT_IMPLICITFAST as i32;
    m.opt.timestep = 0.005;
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
            *m.actuator_forcerange.add(2 * a) = -force_limit;
            *m.actuator_forcerange.add(2 * a + 1) = force_limit;
            for k in 0..6 {
                *m.actuator_gear.add(6 * a + k) = if k == 0 { 1.0 } else { 0.0 };
            }
        }
    }
}

struct State {
    qpos: Vec<f64>,
    qvel: Vec<f64>,
    ctrl: Vec<f64>,
    damp: Vec<f64>,
    arm: Vec<f64>,
}

fn random_states(t: &Tables, m: &mjModel, n: usize, seed: u64, randomise_dofs: bool) -> State {
    let mut r = Rng(seed | 1);
    let (nq, nv, nu) = (t.nq, t.nv, t.nu);
    let mut s = State { qpos: Vec::with_capacity(n * nq), qvel: vec![0.0; n * nv], ctrl: vec![0.0; n * nu], damp: vec![0.0; n * nv], arm: vec![0.0; n * nv] };
    for w in 0..n {
        let mut one = t.qpos0.clone();
        for j in 0..t.njnt {
            let a = t.jnt_qposadr[j] as usize;
            if t.jnt_type[j] == JNT_FREE {
                one[a] = r.uni(-0.5, 0.5);
                one[a + 1] = r.uni(-0.5, 0.5);
                one[a + 2] = r.uni(0.5, 1.5);
                let v: Vec<f64> = (0..4).map(|_| r.uni(-1.0, 1.0)).collect();
                let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-9);
                for k in 0..4 {
                    one[a + 3 + k] = v[k] / nrm;
                }
            } else {
                one[a] += r.uni(-1.0, 1.0);
            }
        }
        s.qpos.extend(one);
        for i in 0..nv {
            s.qvel[w * nv + i] = r.uni(-3.0, 3.0);
            s.damp[w * nv + i] = if randomise_dofs { r.uni(0.0, 0.3) } else { t.dof_damping[i] };
            s.arm[w * nv + i] = if randomise_dofs { r.uni(0.005, 0.03) } else { t.dof_armature[i] };
        }
        for a in 0..nu {
            let (lo, hi) = if t.act_ctrllimited[a] != 0 {
                (t.act_ctrlrange[2 * a], t.act_ctrlrange[2 * a + 1])
            } else if t.act_forcelimited[a] != 0 {
                // Motors: commands up to 1.5x the force limit, so clamping is exercised.
                (1.5 * t.act_forcerange[2 * a], 1.5 * t.act_forcerange[2 * a + 1])
            } else {
                (-1.0, 1.0)
            };
            s.ctrl[w * nu + a] = r.uni(lo, hi);
        }
    }
    let _ = m;
    s
}

struct Bufs {
    qpos: geas_gpu::metal::Buffer,
    qvel: geas_gpu::metal::Buffer,
    ctrl: geas_gpu::metal::Buffer,
    dofp: geas_gpu::metal::Buffer,
    out: geas_gpu::metal::Buffer,
}

fn upload(gpu: &Gpu, t: &Tables, s: &State, n: usize, with_out: bool) -> Bufs {
    let (nq, nv, nu) = (t.nq, t.nv, t.nu);
    let b = Bufs {
        qpos: gpu.buffer(n * nq),
        qvel: gpu.buffer(n * nv),
        ctrl: gpu.buffer(n * nu),
        dofp: gpu.buffer(n * 2 * nv),
        out: gpu.buffer(if with_out { n * 3 * nv } else { 1 }),
    };
    for (d, x) in slice_mut(&b.qpos, n * nq).iter_mut().zip(&s.qpos) {
        *d = *x as f32;
    }
    for (d, x) in slice_mut(&b.qvel, n * nv).iter_mut().zip(&s.qvel) {
        *d = *x as f32;
    }
    for (d, x) in slice_mut(&b.ctrl, n * nu).iter_mut().zip(&s.ctrl) {
        *d = *x as f32;
    }
    let dp = slice_mut(&b.dofp, n * 2 * nv);
    for w in 0..n {
        for i in 0..nv {
            dp[w * 2 * nv + i] = s.damp[w * nv + i] as f32;
            dp[w * 2 * nv + nv + i] = s.arm[w * nv + i] as f32;
        }
    }
    b
}

fn run(gpu: &Gpu, b: &Bufs, n: usize, nsub: usize, write_out: bool) -> f64 {
    gpu.run(&[&b.qpos, &b.qvel, &b.ctrl, &b.dofp, &b.out], &[n as u32, nsub as u32, write_out as u32], n, msl::LANES)
}

/// CPU reference for world w: sets the per-world dof parameters on the (shared) model.
unsafe fn cpu_set(m: *mut mjModel, d: *mut mjData, t: &Tables, s: &State, w: usize) {
    let (nq, nv, nu) = (t.nq, t.nv, t.nu);
    for i in 0..nv {
        *(*m).dof_damping.add(i) = s.damp[w * nv + i];
        *(*m).dof_armature.add(i) = s.arm[w * nv + i];
        *(*d).qvel.add(i) = s.qvel[w * nv + i];
    }
    for k in 0..nq {
        *(*d).qpos.add(k) = s.qpos[w * nq + k];
    }
    for a in 0..nu {
        *(*d).ctrl.add(a) = s.ctrl[w * nu + a];
    }
}

fn max_rel(a: &[f64], b: &[f32]) -> f64 {
    let scale = a.iter().fold(1e-9f64, |m, x| m.max(x.abs()));
    a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((x - *y as f64).abs() / scale))
}

/// Distance between two free-joint aware qpos vectors: max over joints of position / angle error.
fn qpos_err(t: &Tables, a: &[f64], b: &[f32]) -> f64 {
    let mut e = 0f64;
    for j in 0..t.njnt {
        let q = t.jnt_qposadr[j] as usize;
        if t.jnt_type[j] == JNT_FREE {
            for k in 0..3 {
                e = e.max((a[q + k] - b[q + k] as f64).abs());
            }
            // Quaternion component error up to sign (acos of the dot product is too coarse in f32).
            let (mut dp, mut dn) = (0f64, 0f64);
            for k in 0..4 {
                dp = dp.max((a[q + 3 + k] - b[q + 3 + k] as f64).abs());
                dn = dn.max((a[q + 3 + k] + b[q + 3 + k] as f64).abs());
            }
            e = e.max(dp.min(dn));
        } else {
            e = e.max((a[q] - b[q] as f64).abs());
        }
    }
    e
}

fn check(model: &mut Model, t: &Tables, gpu: &Gpu, label: &str, ncheck: usize, randomise: bool) -> bool {
    let (nq, nv) = (t.nq, t.nv);
    let s = random_states(t, model.raw(), ncheck, 7, randomise);
    let b = upload(gpu, t, &s, ncheck, true);
    run(gpu, &b, ncheck, 1, true);
    let out = slice(&b.out, ncheck * 3 * nv).to_vec();
    let q1 = slice(&b.qpos, ncheck * nq).to_vec();
    let v1 = slice(&b.qvel, ncheck * nv).to_vec();

    let m = model.0;
    let d = unsafe { mj_makeData(m) };
    let (mut e_bias, mut e_fsm, mut e_acc, mut e_q, mut e_v) = (0f64, 0f64, 0f64, 0f64, 0f64);
    let mut acc_rel = Vec::new();
    for w in 0..ncheck {
        unsafe {
            cpu_set(m, d, t, &s, w);
            mj_forward(m, d);
            let dd = &*d;
            let bias: Vec<f64> = (0..nv).map(|i| *dd.qfrc_bias.add(i)).collect();
            let fsm: Vec<f64> = (0..nv).map(|i| *dd.qfrc_smooth.add(i)).collect();
            let acc: Vec<f64> = (0..nv).map(|i| *dd.qacc_smooth.add(i)).collect();
            let o = &out[w * 3 * nv..(w + 1) * 3 * nv];
            e_bias = e_bias.max(max_rel(&bias, &o[..nv]));
            e_fsm = e_fsm.max(max_rel(&fsm, &o[2 * nv..]));
            e_acc = e_acc.max(max_rel(&acc, &o[nv..2 * nv]));
            for i in 0..nv {
                if acc[i].abs() > 1e-3 {
                    acc_rel.push((acc[i] - o[nv + i] as f64).abs() / acc[i].abs());
                }
            }
            mj_step(m, d);
            let qp: Vec<f64> = (0..nq).map(|k| *dd.qpos.add(k)).collect();
            let qv: Vec<f64> = (0..nv).map(|i| *dd.qvel.add(i)).collect();
            e_q = e_q.max(qpos_err(t, &qp, &q1[w * nq..(w + 1) * nq]));
            e_v = e_v.max(max_rel(&qv, &v1[w * nv..(w + 1) * nv]));
        }
    }
    acc_rel.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = acc_rel.get(acc_rel.len() / 2).copied().unwrap_or(0.0);
    let p99 = acc_rel.get(acc_rel.len() * 99 / 100).copied().unwrap_or(0.0);
    let pass = e_bias < 1e-4 && e_fsm < 1e-4 && e_acc < 1e-3 && e_q < 1e-5 && e_v < 1e-3;
    println!("[{label}] L0 vs MuJoCo C float64, {ncheck} random states (constraints off):");
    println!("  qfrc_bias    max err {e_bias:.2e} (relative to the world's max |bias|)");
    println!("  qfrc_smooth  max err {e_fsm:.2e}");
    println!("  qacc_smooth  max err {e_acc:.2e}; per-entry relative median {med:.2e}, p99 {p99:.2e}");
    println!("  one step     qpos max err {e_q:.2e} (m or rad), qvel max err {e_v:.2e} (relative)");

    // Trajectories: 10 and 100 steps from the same random states.
    for &k in &[10usize, 100] {
        let b = upload(gpu, t, &s, ncheck, false);
        run(gpu, &b, ncheck, k, false);
        let q = slice(&b.qpos, ncheck * nq);
        let mut errs = Vec::new();
        for w in 0..ncheck {
            unsafe {
                cpu_set(m, d, t, &s, w);
                for _ in 0..k {
                    mj_step(m, d);
                }
                let qp: Vec<f64> = (0..nq).map(|i| *(*d).qpos.add(i)).collect();
                errs.push(qpos_err(t, &qp, &q[w * nq..(w + 1) * nq]));
            }
        }
        errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "  {k:>3} steps    qpos err median {:.2e}, p90 {:.2e}, max {:.2e}",
            errs[errs.len() / 2],
            errs[errs.len() * 9 / 10],
            errs[errs.len() - 1]
        );
    }
    unsafe { mj_deleteData(d) };
    println!("  {}", if pass { "PASS" } else { "FAIL" });
    pass
}

fn speed(model: &Model, t: &Tables, gpu: &Gpu, label: &str, worlds: &[usize], nsub: usize) {
    println!("[{label}] speed: {nsub} sub-steps per launch, physics steps per second, median of 10 launches");
    println!("{:>8} {:>14} {:>14} {:>14} {:>8}", "worlds", "GPU steps/s", "GPU wall/s", "CPU steps/s", "GPU/CPU");
    for &n in worlds {
        let s = random_states(t, model.raw(), n, 11, false);
        let b = upload(gpu, t, &s, n, false);
        let (mut gt, mut wt) = (Vec::new(), Vec::new());
        for i in 0..13 {
            // Fresh state each launch so worlds never drift far from the start.
            slice_mut(&b.qpos, n * t.nq).iter_mut().zip(&s.qpos).for_each(|(d, x)| *d = *x as f32);
            slice_mut(&b.qvel, n * t.nv).iter_mut().zip(&s.qvel).for_each(|(d, x)| *d = *x as f32);
            let st = Instant::now();
            let g = run(gpu, &b, n, nsub, false);
            if i >= 3 {
                gt.push(g);
                wt.push(st.elapsed().as_secs_f64());
            }
        }
        gt.sort_by(|a, b| a.partial_cmp(b).unwrap());
        wt.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let g_rate = (n * nsub) as f64 / gt[gt.len() / 2];
        let w_rate = (n * nsub) as f64 / wt[wt.len() / 2];

        let datas: Vec<Data> = (0..n).map(|_| Data(unsafe { mj_makeData(model.0) })).collect();
        let reset = |datas: &Vec<Data>| {
            datas.par_iter().enumerate().for_each(|(w, d)| unsafe {
                for k in 0..t.nq {
                    *(*d.0).qpos.add(k) = s.qpos[w * t.nq + k];
                }
                for i in 0..t.nv {
                    *(*d.0).qvel.add(i) = s.qvel[w * t.nv + i];
                }
                for a in 0..t.nu {
                    *(*d.0).ctrl.add(a) = s.ctrl[w * t.nu + a];
                }
            })
        };
        let mp = &*model;
        let mut ct = Vec::new();
        for i in 0..6 {
            reset(&datas);
            let st = Instant::now();
            datas.par_iter().for_each(|d| unsafe {
                for _ in 0..nsub {
                    mj_step(mp.0, d.0);
                }
            });
            if i >= 1 {
                ct.push(st.elapsed().as_secs_f64());
            }
        }
        ct.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let c_rate = (n * nsub) as f64 / ct[ct.len() / 2];
        for d in datas {
            unsafe { mj_deleteData(d.0) };
        }
        println!("{n:>8} {g_rate:>14.0} {w_rate:>14.0} {c_rate:>14.0} {:>7.1}x", w_rate / c_rate);
    }
}

pub fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = env!("CARGO_MANIFEST_DIR").to_string() + "/../..";
    let model_path = arg(
        &args,
        "--model",
        &(root + "/third_party/microduck-replica/software/training/src/mjlab_microduck/robot/microduck/scene_walk.xml"),
    );
    let variant = arg(&args, "--variant", "both");
    let worlds: Vec<usize> = arg(&args, "--worlds", "1024,4096,16384").split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    let ncheck: usize = arg(&args, "--check", "256").parse().unwrap();
    let nsub: usize = arg(&args, "--nsub", "4").parse().unwrap();
    let variants: Vec<&str> = match variant.as_str() {
        "both" => vec!["raw", "geas"],
        v => vec![if v == "geas" { "geas" } else { "raw" }],
    };
    let mut all_pass = true;
    for v in variants {
        let mut model = Model::load(&model_path).expect("model");
        if v == "geas" {
            to_geas(model.raw_mut(), 1.5);
        }
        model.raw_mut().opt.disableflags |= mjtDisableBit::mjDSBL_CONSTRAINT as i32;
        let t = match Tables::from_model(model.raw()) {
            Ok(t) => t,
            Err(e) => {
                println!("[{v}] SKIP: unsupported model: {e}");
                continue;
            }
        };
        let mut src = msl::generate(&t);
        if args.iter().any(|a| a == "--msl-in") {
            // Experiments: run a hand-edited copy of the generated source.
            src = std::fs::read_to_string(arg(&args, "--msl-in", "kernel.metal")).unwrap();
        }
        if args.iter().any(|a| a == "--msl") {
            std::fs::write(arg(&args, "--msl", "kernel.metal"), &src).unwrap();
        }
        let t0 = Instant::now();
        let gpu = match Gpu::new(&src, msl::KERNEL_STEP) {
            Ok(g) => g,
            Err(e) => {
                println!("SKIP: {e}");
                return;
            }
        };
        println!(
            "[{v}] model {}  nbody {} nq {} nv {} nu {}  dt {} integrator {}  device {}  compile {:.0} ms",
            model_path.rsplit('/').next().unwrap(),
            t.nbody,
            t.nq,
            t.nv,
            t.nu,
            t.timestep,
            if t.integrator == 0 { "Euler" } else { "implicitfast" },
            gpu.name(),
            t0.elapsed().as_secs_f64() * 1e3
        );
        println!("[{v}] kernel: max threads per threadgroup, SIMD width, threadgroup memory = {:?}", gpu.info());
        all_pass &= check(&mut model, &t, &gpu, v, ncheck, v == "geas");
        if !worlds.is_empty() {
            // Speed uses the model's own dof parameters on both sides.
            let t2 = Tables::from_model(model.raw()).unwrap();
            speed(&model, &t2, &gpu, v, &worlds, nsub);
        }
    }
    if !all_pass {
        std::process::exit(1);
    }
}
