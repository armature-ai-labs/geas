// Phase 1b check: collisions and constraint rows on the GPU vs MuJoCo C (mj_forward).
//
//   cons_check [--model scene_walk.xml] [--variant raw|geas|both] [--check 1024] [--msl out.metal]
//
// Random states near the ground (feet touching or through the floor, joints past their limits,
// random velocities, per-world dof friction loss and foot friction). Compares per world: contact
// count and points, number of constraint rows, and per row: type, Jacobian, pos, R, D, aref.
// Worlds whose MuJoCo contacts include unsupported pairs (mesh-mesh self collision) are counted
// and skipped.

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
        let src = msl_cons::generate(&t, &c);
        if args.iter().any(|a| a == "--msl") {
            std::fs::write(arg(&args, "--msl", "cons.metal"), &src).unwrap();
        }
        let gpu = match Gpu::new(&src, msl_cons::KERNEL_CONS) {
            Ok(g) => g,
            Err(e) => {
                println!("SKIP: {e}");
                return;
            }
        };
        let (nq, nv, np) = (t.nq, t.nv, c.pairs.len());
        let np1 = np.max(1);
        let efs = nv + 8;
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
        let (mut qpos, mut qvel, mut dofp, mut pairf) = (vec![0f64; n * nq], vec![0f64; n * nv], vec![0f64; n * 3 * nv], vec![0f64; n * np1]);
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
            for p in 0..np {
                pairf[w * np1 + p] = if v == "geas" && c.pairs[p].mesh_decides_friction { r.uni(0.4, 1.3) } else { c.pairs[p].friction[0] };
            }
        }

        // GPU.
        let up = |x: &[f64]| {
            let b = gpu.buffer(x.len());
            slice_mut(&b, x.len()).iter_mut().zip(x).for_each(|(d, s)| *d = *s as f32);
            b
        };
        let (bq, bv, bd, bp) = (up(&qpos), up(&qvel), up(&dofp), up(&pairf));
        let befc = gpu.buffer(n * c.nefc_max * efs);
        let stride = 3 + c.cmax * 5;
        let binfo = gpu.buffer(n * stride);
        let bmi = gpu.buffer(c.mesh.ints.len().max(1));
        // Int data in a float buffer, bit for bit.
        slice_mut(&bmi, c.mesh.ints.len()).iter_mut().zip(&c.mesh.ints).for_each(|(d, s)| *d = f32::from_bits(*s as u32));
        let bmf = gpu.buffer(c.mesh.floats.len().max(1));
        slice_mut(&bmf, c.mesh.floats.len()).copy_from_slice(&c.mesh.floats);
        let gt = gpu.run(&[&bq, &bv, &bd, &bp, &befc, &binfo, &bmi, &bmf], &[n as u32], n, geas_gpu::msl::LANES);
        let efc = slice(&befc, n * c.nefc_max * efs);
        let info = slice(&binfo, n * stride);
        let rows_of = |dim: i32| if dim == 1 { 1usize } else { 2 * (dim as usize - 1) };

        // CPU reference and comparison. Contacts are matched by geom pair and position (MuJoCo's
        // narrowphase order is not the GPU's pair order); rows are compared contact by contact.
        let m = model.0;
        let d = unsafe { mj_makeData(m) };
        let (mut skipped, mut cmp, mut ncon_mismatch, mut nefc_mismatch, mut type_mismatch, mut overflow) = (0, 0, 0, 0, 0, 0);
        let (mut e_j, mut e_pos, mut e_r, mut e_aref, mut e_vel, mut e_cpos) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
        let mut rows_total = 0usize;
        let mut with_contacts = 0;
        let mut kinds = std::collections::BTreeMap::<i32, usize>::new();
        let mut e_j_ill = 0f64;
        let mut ej_kind = std::collections::BTreeMap::<i32, (f64, f64)>::new();
        let mut first_bad: Option<String> = None;
        for w in 0..n {
            unsafe {
                for i in 0..nv {
                    *(*m).dof_frictionloss.add(i) = dofp[w * 3 * nv + 2 * nv + i];
                    *(*m).dof_armature.add(i) = dofp[w * 3 * nv + nv + i];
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
                }
                mj_forward(m, d);
                let dd = &*d;
                // MuJoCo contacts: (pair, pos, dist, efc address).
                let mut cpu: Vec<(usize, [f64; 3], f64, i32)> = Vec::new();
                let mut unsupported = false;
                for i in 0..dd.ncon as usize {
                    let con = &*dd.contact.add(i);
                    match c.pairs.iter().position(|p| p.plane_geom == con.geom[0] && p.mesh_geom == con.geom[1]) {
                        Some(p) => cpu.push((p, con.pos, con.dist, con.efc_address)),
                        None => unsupported = true,
                    }
                }
                if unsupported {
                    skipped += 1;
                    continue;
                }
                cmp += 1;
                let o = &info[w * stride..(w + 1) * stride];
                if o[2] > 0.0 {
                    overflow += 1;
                    continue;
                }
                // GPU contacts with their first row (rows: friction loss, limits, then contacts).
                let gn = o[1] as usize;
                let nfront = o[0] as usize
                    - (0..gn)
                        .filter(|&i| (o[3 + 5 * i + 4] as f64) < c.pairs[o[3 + 5 * i] as usize].margin)
                        .map(|i| rows_of(c.pairs[o[3 + 5 * i] as usize].condim))
                        .sum::<usize>();
                let mut gpu: Vec<(usize, [f64; 3], f64, i32)> = Vec::new();
                let mut adr = nfront as i32;
                for i in 0..gn {
                    let p = o[3 + 5 * i] as usize;
                    let dist = o[3 + 5 * i + 4] as f64;
                    let pos = [o[4 + 5 * i] as f64, o[5 + 5 * i] as f64, o[6 + 5 * i] as f64];
                    let a = if dist < c.pairs[p].margin {
                        let a = adr;
                        adr += rows_of(c.pairs[p].condim) as i32;
                        a
                    } else {
                        -1
                    };
                    gpu.push((p, pos, dist, a));
                }
                if !cpu.is_empty() {
                    with_contacts += 1;
                }
                // Match each MuJoCo contact to the nearest unused GPU contact of the same pair.
                let mut used = vec![false; gpu.len()];
                let mut matched: Vec<(usize, usize)> = Vec::new();
                let mut con_ok = cpu.len() == gpu.len();
                for (ci, x) in cpu.iter().enumerate() {
                    let best = (0..gpu.len())
                        .filter(|&g| !used[g] && gpu[g].0 == x.0)
                        .min_by(|&a, &b| {
                            let da: f64 = (0..3).map(|k| (gpu[a].1[k] - x.1[k]).powi(2)).sum();
                            let db: f64 = (0..3).map(|k| (gpu[b].1[k] - x.1[k]).powi(2)).sum();
                            da.partial_cmp(&db).unwrap()
                        });
                    match best {
                        Some(g) => {
                            used[g] = true;
                            matched.push((ci, g));
                            for k in 0..3 {
                                e_cpos = e_cpos.max((x.1[k] - gpu[g].1[k]).abs());
                            }
                            e_cpos = e_cpos.max((x.2 - gpu[g].2).abs());
                            *kinds.entry(c.pairs[x.0].kind).or_default() += 1;
                        }
                        None => con_ok = false,
                    }
                }
                if !con_ok {
                    ncon_mismatch += 1;
                    if first_bad.is_none() {
                        let gp = |v: &Vec<(usize, [f64; 3], f64, i32)>| {
                            let mut x: Vec<(i32, i32)> = v.iter().map(|y| (c.pairs[y.0].plane_geom, c.pairs[y.0].mesh_geom)).collect();
                            x.sort();
                            x
                        };
                        first_bad = Some(format!("world {w}: contact geom pairs GPU {:?} vs MuJoCo {:?}", gp(&gpu), gp(&cpu)));
                    }
                    continue;
                }
                let nefc = dd.nefc as usize;
                if o[0] as usize != nefc {
                    nefc_mismatch += 1;
                    continue;
                }
                rows_total += nefc;
                // Row pairs (MuJoCo row, GPU row): the front rows in order, then each contact's rows.
                let mut rowpairs: Vec<(usize, usize, i32, f64)> = (0..nfront).map(|i| (i, i, -1, 0.0)).collect();
                for &(ci, g) in &matched {
                    if cpu[ci].3 < 0 || gpu[g].3 < 0 {
                        if (cpu[ci].3 < 0) != (gpu[g].3 < 0) {
                            type_mismatch += 1;
                        }
                        continue;
                    }
                    for e in 0..rows_of(c.pairs[cpu[ci].0].condim) {
                        rowpairs.push((cpu[ci].3 as usize + e, gpu[g].3 as usize + e, c.pairs[cpu[ci].0].kind, center_gap(&c.pairs[cpu[ci].0], cpu[ci].2)));
                    }
                }
                for (i, gi, kind, gap) in rowpairs {
                    let row = &efc[(w * c.nefc_max + gi) * efs..(w * c.nefc_max + gi + 1) * efs];
                    let ty = *dd.efc_type.add(i);
                    let gty = match row[nv + 7] as i32 {
                        0 => 1,
                        1 => 3,
                        _ => {
                            if c.pairs.iter().all(|p| p.condim == 1) {
                                5
                            } else {
                                6
                            }
                        }
                    };
                    // condim 1 contacts are frictionless (5) even in a pyramidal model.
                    if ty != gty && !(ty == 5 && gty == 6) {
                        type_mismatch += 1;
                        break;
                    }
                    let jr: Vec<f64> = (0..nv).map(|j| *dd.efc_J.add(i * nv + j)).collect();
                    let js = jr.iter().fold(1e-9f64, |a, x| a.max(x.abs()));
                    let mut ej = 0f64;
                    for j in 0..nv {
                        ej = ej.max((jr[j] - row[j] as f64).abs() / js);
                    }
                    // Sphere-centre gaps under 5 mm (deeply overlapping capsules) make the contact
                    // normal ill-conditioned in float32; those rows are bounded separately.
                    if kind >= 4 && gap < 0.005 {
                        e_j_ill = e_j_ill.max(ej);
                    } else {
                        e_j = e_j.max(ej);
                    }
                    let k = ej_kind.entry(kind).or_insert((0f64, 0f64));
                    if ej > k.0 {
                        *k = (ej, gap);
                    }
                    e_pos = e_pos.max((*dd.efc_pos.add(i) - row[nv] as f64).abs());
                    let rr = *dd.efc_R.add(i);
                    e_r = e_r.max((rr - row[nv + 3] as f64).abs() / rr.abs());
                    let ar = *dd.efc_aref.add(i);
                    e_aref = e_aref.max((ar - row[nv + 5] as f64).abs() / ar.abs().max(1.0));
                    let vl = *dd.efc_vel.add(i);
                    e_vel = e_vel.max((vl - row[nv + 6] as f64).abs() / vl.abs().max(1.0));
                }
            }
        }
        unsafe { mj_deleteData(d) };
        let matched = cmp - ncon_mismatch - nefc_mismatch - overflow;
        let pass = overflow * 100 <= cmp && ncon_mismatch * 100 <= cmp && nefc_mismatch == 0 && type_mismatch == 0 && e_j < 1e-4 && e_j_ill < 1e-3 && e_pos < 1e-5 && e_r < 1e-3 && e_aref < 1e-3 && e_cpos < 1e-5;
        println!("[{v}] L0 vs MuJoCo C float64, {n} random states near the floor (GPU {:.2} ms):", gt * 1e3);
        println!("  skipped (unsupported self-collision contacts in MuJoCo): {skipped}");
        println!("  compared {cmp} worlds, {with_contacts} with contacts; contact mismatch {ncon_mismatch}, row count mismatch {nefc_mismatch}, row type mismatch {type_mismatch}, contact list overflow {overflow}");
        println!("  matched contacts by kind (0 plane-mesh, 1 plane-sphere, 2 plane-capsule, 3 plane-box, 4 sphere-sphere, 5 sphere-capsule, 6 capsule-capsule): {kinds:?}");
        if let Some(b) = &first_bad {
            println!("  first contact mismatch: {b}");
        }
        println!("  {matched} worlds, {rows_total} rows: contact points / depths max err {e_cpos:.2e} m");
        println!("  Jacobian max err {e_j:.2e} (relative to the row's max), pos {e_pos:.2e}, R {e_r:.2e} (relative), aref {e_aref:.2e}, vel {e_vel:.2e}");
        println!("  Jacobian max err for self contacts with sphere centres under 5 mm apart (float32 normal): {e_j_ill:.2e}");
        println!("  Jacobian max err by kind (-1 joint rows), with the sphere-centre gap of that contact: {ej_kind:?}");
        println!("  {}", if pass { "PASS" } else { "FAIL" });
        all_pass &= pass;
    }
    if !all_pass {
        std::process::exit(1);
    }
}

/// Distance between the two sphere centres of a sphere-type contact (dist + radii); 0 otherwise.
fn center_gap(p: &geas_gpu::coll::PlanePair, dist: f64) -> f64 {
    use geas_gpu::coll::*;
    match p.kind {
        KIND_SPHERE_SPHERE | KIND_SPHERE_CAPSULE | KIND_CAPSULE_CAPSULE => dist + p.size1[0] + p.size2[0],
        _ => 0.0,
    }
}
