// Phase 0 check and speed reading for the Apple GPU kinematics + mass-matrix kernel.
//
//   gpu_check [--model scene.xml] [--worlds 1024,4096,16384] [--check 512] [--reps 4] [--msl out.metal]
//
// 1. L0 conformance: random poses through the GPU kernel (float32) and MuJoCo C (float64:
//    mj_kinematics, mj_comPos, mj_crb, mj_fullM); reports max errors and a PASS/FAIL line.
// 2. Speed: GPU kernel time vs MuJoCo C on all CPU cores (rayon) for the same stages.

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

fn random_qpos(t: &Tables, n: usize, seed: u64) -> Vec<f64> {
    let mut r = Rng(seed | 1);
    let mut q = Vec::with_capacity(n * t.nq);
    for _ in 0..n {
        let mut one = t.qpos0.clone();
        for j in 0..t.njnt {
            let a = t.jnt_qposadr[j] as usize;
            if t.jnt_type[j] == JNT_FREE {
                one[a] = r.uni(-0.5, 0.5);
                one[a + 1] = r.uni(-0.5, 0.5);
                one[a + 2] = r.uni(0.05, 0.3);
                let v: Vec<f64> = (0..4).map(|_| r.uni(-1.0, 1.0)).collect();
                let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-9);
                for k in 0..4 {
                    one[a + 3 + k] = v[k] / nrm;
                }
            } else {
                one[a] += r.uni(-1.0, 1.0);
            }
        }
        q.extend(one);
    }
    q
}

fn arg(args: &[String], key: &str, default: &str) -> String {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| default.into())
}

pub fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = env!("CARGO_MANIFEST_DIR").to_string() + "/../..";
    let model_path = arg(
        &args,
        "--model",
        &(root.clone() + "/third_party/microduck-replica/software/training/src/mjlab_microduck/robot/microduck/scene.xml"),
    );
    let worlds: Vec<usize> = arg(&args, "--worlds", "1024,4096,16384").split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    let ncheck: usize = arg(&args, "--check", "512").parse().unwrap();
    let reps: usize = arg(&args, "--reps", "4").parse().unwrap();

    let model = Model::load(&model_path).expect("model");
    let m = model.raw();
    let t = Tables::from_model(m).expect("unsupported model");
    let src = msl::generate(&t);
    if args.iter().any(|a| a == "--msl") {
        std::fs::write(arg(&args, "--msl", "kernel.metal"), &src).unwrap();
    }
    let t0 = Instant::now();
    let gpu = match Gpu::new(&src, msl::KERNEL) {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: {e}");
            return;
        }
    };
    println!(
        "model {}  nbody {} nq {} nv {}  levels {} (width {})  device {}  compile {:.0} ms",
        model_path.rsplit('/').next().unwrap(),
        t.nbody,
        t.nq,
        t.nv,
        t.levels.len(),
        t.level_width(),
        gpu.name(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    let (nb, nq, nv) = (t.nbody, t.nq, t.nv);

    // ---------- L0 conformance ----------
    let q = random_qpos(&t, ncheck, 7);
    let qb = gpu.buffer(ncheck * nq);
    for (d, s) in slice_mut(&qb, ncheck * nq).iter_mut().zip(&q) {
        *d = *s as f32;
    }
    let (xb, mb, cb) = (gpu.buffer(ncheck * nb * 7), gpu.buffer(ncheck * nv * nv), gpu.buffer(ncheck * nb * 3));
    gpu.run(&[&qb, &xb, &mb, &cb], &[ncheck as u32, 1, 1], ncheck, msl::LANES);
    let (gx, gm, gc) = (slice(&xb, ncheck * nb * 7), slice(&mb, ncheck * nv * nv), slice(&cb, ncheck * nb * 3));
    let d = unsafe { mj_makeData(model.0) };
    let mut full = vec![0f64; nv * nv];
    let (mut e_pos, mut e_quat, mut e_com, mut e_m) = (0f64, 0f64, 0f64, 0f64);
    let mut rel_m = Vec::new();
    for w in 0..ncheck {
        unsafe {
            let dd = &mut *d;
            for k in 0..nq {
                *dd.qpos.add(k) = q[w * nq + k];
            }
            mj_kinematics(model.0, d);
            mj_comPos(model.0, d);
            mj_crb(model.0, d);
            mj_fullM(model.0, d, full.as_mut_ptr());
            for b in 1..nb {
                for k in 0..3 {
                    e_pos = e_pos.max((*dd.xpos.add(3 * b + k) - gx[(w * nb + b) * 7 + k] as f64).abs());
                    e_com = e_com.max((*dd.subtree_com.add(3 * b + k) - gc[(w * nb + b) * 3 + k] as f64).abs());
                }
                let (mut dp, mut dn) = (0f64, 0f64);
                for k in 0..4 {
                    let a = *dd.xquat.add(4 * b + k);
                    let g = gx[(w * nb + b) * 7 + 3 + k] as f64;
                    dp = dp.max((a - g).abs());
                    dn = dn.max((a + g).abs());
                }
                e_quat = e_quat.max(dp.min(dn));
            }
        }
        let scale = full.iter().fold(0f64, |a, x| a.max(x.abs()));
        for k in 0..nv * nv {
            let diff = (full[k] - gm[w * nv * nv + k] as f64).abs();
            e_m = e_m.max(diff / scale);
            if full[k].abs() > 1e-6 * scale {
                rel_m.push(diff / full[k].abs());
            }
        }
    }
    unsafe { mj_deleteData(d) };
    rel_m.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = rel_m[rel_m.len() / 2];
    let p99 = rel_m[rel_m.len() * 99 / 100];
    let pass = e_pos < 1e-5 && e_quat < 1e-5 && e_com < 1e-5 && e_m < 1e-5;
    println!("L0 vs MuJoCo C float64, {ncheck} random poses:");
    println!("  body position  max abs err {e_pos:.2e} m");
    println!("  body rotation  max abs err {e_quat:.2e} (quaternion)");
    println!("  subtree com    max abs err {e_com:.2e} m");
    println!("  mass matrix    max err {e_m:.2e} (relative to max |M|); per-entry relative median {med:.2e}, p99 {p99:.2e}");
    println!("  {}", if pass { "PASS: matches MuJoCo C to 1e-5" } else { "FAIL" });
    if !pass {
        std::process::exit(1);
    }

    // ---------- speed ----------
    if worlds.is_empty() {
        return;
    }
    println!("speed: {reps} evaluations per world per launch (like 4 physics sub-steps), median of 10 launches");
    println!("{:>8} {:>14} {:>14} {:>14} {:>8}", "worlds", "GPU evals/s", "GPU wall/s", "CPU evals/s", "GPU/CPU");
    for &n in &worlds {
        let q = random_qpos(&t, n, 11);
        let qb = gpu.buffer(n * nq);
        for (d, s) in slice_mut(&qb, n * nq).iter_mut().zip(&q) {
            *d = *s as f32;
        }
        let (xb, mb, cb) = (gpu.buffer(1), gpu.buffer(1), gpu.buffer(1));
        let mut gt = Vec::new();
        let mut wt = Vec::new();
        for i in 0..13 {
            let s = Instant::now();
            let g = gpu.run(&[&qb, &xb, &mb, &cb], &[n as u32, reps as u32, 0], n, msl::LANES);
            if i >= 3 {
                gt.push(g);
                wt.push(s.elapsed().as_secs_f64());
            }
        }
        gt.sort_by(|a, b| a.partial_cmp(b).unwrap());
        wt.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let gpu_rate = (n * reps) as f64 / gt[gt.len() / 2];
        let wall_rate = (n * reps) as f64 / wt[wt.len() / 2];

        let datas: Vec<Data> = (0..n).map(|_| Data(unsafe { mj_makeData(model.0) })).collect();
        datas.par_iter().enumerate().for_each(|(w, d)| unsafe {
            for k in 0..nq {
                *(*d.0).qpos.add(k) = q[w * nq + k];
            }
        });
        let mp = &model;
        let mut ct = Vec::new();
        for i in 0..6 {
            let s = Instant::now();
            datas.par_iter().for_each(|d| unsafe {
                for _ in 0..reps {
                    mj_kinematics(mp.0, d.0);
                    mj_comPos(mp.0, d.0);
                    mj_crb(mp.0, d.0);
                }
            });
            if i >= 1 {
                ct.push(s.elapsed().as_secs_f64());
            }
        }
        ct.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let cpu_rate = (n * reps) as f64 / ct[ct.len() / 2];
        for d in datas {
            unsafe { mj_deleteData(d.0) };
        }
        println!("{n:>8} {gpu_rate:>14.0} {wall_rate:>14.0} {cpu_rate:>14.0} {:>7.1}x", wall_rate / cpu_rate);
    }
}
