// Phase 1c check: forward dynamics with constraints (Newton solver) on the GPU vs MuJoCo C.
//
//   solve_check [--model scene_walk.xml] [--variant raw|geas|both] [--check 1024] [--msl out.metal]
//
// Same random states as cons_check plus random controls. Two passes: cold start (qacc_warmstart
// = 0, MuJoCo's first step) and warm start (qacc_warmstart = MuJoCo's answer). Compares qacc and
// qfrc_constraint against mj_forward, and the solver iteration counts. Worlds with unsupported
// contacts (mesh-mesh self collision) are skipped.

use geas_gpu::coll::ConTables;
use geas_gpu::metal::{slice, slice_mut, Gpu};
use geas_gpu::model::{Model, Tables, JNT_FREE};
use geas_gpu::msl_cons;
use mujoco_rs::mujoco_c::*;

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
        let src = msl_cons::generate_solve(&t, &c);
        if args.iter().any(|a| a == "--msl") {
            std::fs::write(arg(&args, "--msl", "solve.metal"), &src).unwrap();
        }
        let gpu = match Gpu::new(&src, msl_cons::KERNEL_SOLVE) {
            Ok(g) => g,
            Err(e) => {
                println!("SKIP: {e}");
                return;
            }
        };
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

        // GPU buffers.
        let up = |x: &[f64]| {
            let b = gpu.buffer(x.len());
            slice_mut(&b, x.len()).iter_mut().zip(x).for_each(|(d, s)| *d = *s as f32);
            b
        };
        let (bq, bv, bc, bd, bp) = (up(&qpos), up(&qvel), up(&ctrl), up(&dofp), up(&pairf));
        let befc = gpu.buffer(n * c.nefc_max * (nv + 8));
        let sol_stride = 2 * nv * nv + t.nv * 10 + 8 * c.nefc_max + 4 * nv * nv; // generous
        let bsol = gpu.buffer(n * sol_stride);
        let bout = gpu.buffer(n * (2 * nv + 2));
        let bmi = gpu.buffer(c.mesh.ints.len().max(1));
        slice_mut(&bmi, c.mesh.ints.len()).iter_mut().zip(&c.mesh.ints).for_each(|(d, s)| *d = f32::from_bits(*s as u32));
        let bmf = gpu.buffer(c.mesh.floats.len().max(1));
        slice_mut(&bmf, c.mesh.floats.len()).copy_from_slice(&c.mesh.floats);

        // CPU reference (cold start), also the warm start for pass 2.
        let m = model.0;
        let d = unsafe { mj_makeData(m) };
        let mut cpu_qacc = vec![0f64; n * nv];
        let mut cpu_qfrc = vec![0f64; n * nv];
        let mut cpu_iter = vec![0i32; n];
        let mut skip = vec![false; n];
        let cpu_pass = |ws: &[f64], cpu_qacc: &mut Vec<f64>, cpu_qfrc: &mut Vec<f64>, cpu_iter: &mut Vec<i32>, skip: &mut Vec<bool>| unsafe {
            for w in 0..n {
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
                    *(*d).qpos.add(k) = qpos[w * nq + k];
                }
                for i in 0..nv {
                    *(*d).qvel.add(i) = qvel[w * nv + i];
                    *(*d).qacc_warmstart.add(i) = ws[w * nv + i];
                }
                for a in 0..nu {
                    *(*d).ctrl.add(a) = ctrl[w * nu + a];
                }
                mj_forward(m, d);
                let dd = &*d;
                skip[w] = (0..dd.ncon as usize).any(|i| {
                    let con = &*dd.contact.add(i);
                    !c.pairs.iter().any(|p| p.plane_geom == con.geom[0] && p.mesh_geom == con.geom[1])
                });
                for i in 0..nv {
                    cpu_qacc[w * nv + i] = *dd.qacc.add(i);
                    cpu_qfrc[w * nv + i] = *dd.qfrc_constraint.add(i);
                }
                cpu_iter[w] = dd.solver_niter[0];
            }
        };
        let zeros = vec![0f64; n * nv];
        let mut pass_ok = true;
        for (label, warm) in [("cold start", false), ("warm start", true)] {
            let ws: Vec<f64> = if warm { cpu_qacc.clone() } else { zeros.clone() };
            cpu_pass(&ws, &mut cpu_qacc, &mut cpu_qfrc, &mut cpu_iter, &mut skip);
            let bws = up(&ws);
            let gt = gpu.run(&[&bq, &bv, &bc, &bd, &bp, &bws, &befc, &bsol, &bout, &bmi, &bmf], &[n as u32], n, geas_gpu::msl::LANES);
            let out = slice(&bout, n * (2 * nv + 2));
            let (mut cmp, mut nskip) = (0, 0);
            let mut errs = Vec::new();
            let mut ferrs = Vec::new();
            let (mut it_g, mut it_c) = (0usize, 0usize);
            for w in 0..n {
                if skip[w] {
                    nskip += 1;
                    continue;
                }
                cmp += 1;
                let o = &out[w * (2 * nv + 2)..];
                let qa = &cpu_qacc[w * nv..(w + 1) * nv];
                let qf = &cpu_qfrc[w * nv..(w + 1) * nv];
                let sa = qa.iter().fold(1.0f64, |a, x| a.max(x.abs()));
                let sf = qf.iter().fold(1.0f64, |a, x| a.max(x.abs()));
                let ew = (0..nv).fold(0f64, |a, i| a.max((qa[i] - o[i] as f64).abs() / sa));
                if ew > 1e-3 && std::env::var("GEAS_DEBUG").is_ok() {
                    println!("    bad world {w}: err {ew:.2e}, GPU nefc {} iters {}, MuJoCo iters {}", o[2 * nv], o[2 * nv + 1], cpu_iter[w]);
                }
                errs.push(ew);
                ferrs.push((0..nv).fold(0f64, |a, i| a.max((qf[i] - o[nv + i] as f64).abs() / sf)));
                it_g += o[2 * nv + 1] as usize;
                it_c += cpu_iter[w] as usize;
            }
            errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ferrs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let q = |v: &Vec<f64>, f: f64| v[((v.len() as f64 - 1.0) * f) as usize];
            println!("[{v}] {label}: {cmp} worlds compared ({nskip} skipped), GPU {:.2} ms", gt * 1e3);
            println!("  qacc error (relative to the world's max |qacc|, >= 1): median {:.2e}, p99 {:.2e}, max {:.2e}", q(&errs, 0.5), q(&errs, 0.99), q(&errs, 1.0));
            println!("  qfrc_constraint error (relative): median {:.2e}, p99 {:.2e}, max {:.2e}", q(&ferrs, 0.5), q(&ferrs, 0.99), q(&ferrs, 1.0));
            println!("  solver iterations: GPU mean {:.2}, MuJoCo mean {:.2}", it_g as f64 / cmp as f64, it_c as f64 / cmp as f64);
            pass_ok &= q(&errs, 0.99) < 1e-3 && q(&ferrs, 0.99) < 1e-3;
        }
        unsafe { mj_deleteData(d) };
        println!("  {}", if pass_ok { "PASS" } else { "FAIL" });
        all_pass &= pass_ok;
    }
    if !all_pass {
        std::process::exit(1);
    }
}
