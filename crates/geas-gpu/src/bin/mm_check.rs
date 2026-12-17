//! Mesh-mesh (self) collisions on the GPU (geas_mm: MuJoCo nativeccd GJK + EPA + multi-contact)
//! vs MuJoCo C's mj_collision.
//!
//!   mm_check [--model scene_walk.xml] [--check 4096] [--scale 1.0] [--worlds 16384]
//!
//! Random leg poses (hinge angles uniform in range, scaled around qpos0), base at qpos0. Per
//! mesh-mesh pair: contact count, then per contact (same order) position, normal and distance.
//! --worlds also times the geas_mm kernel alone at that many worlds.

#[cfg(target_os = "macos")]
fn main() {
    use geas_gpu::coll::{ConTables, KIND_MESH_MESH};
    use geas_gpu::model::{Model, JNT_HINGE};
    use geas_gpu::msl_mm::MM_STRIDE;
    use geas_gpu::stepper::GpuStepper;
    use mujoco_rs::mujoco_c::*;

    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str, d: &str| -> String {
        args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| d.into())
    };
    let root = env!("CARGO_MANIFEST_DIR").to_string() + "/../..";
    let path = arg(
        "--model",
        &(root + "/third_party/microduck-replica/software/training/src/mjlab_microduck/robot/microduck/scene_walk.xml"),
    );
    let n: usize = arg("--check", "4096").parse().unwrap();
    let scale: f64 = arg("--scale", "1.0").parse().unwrap();
    let mut model = Model::load(&path).expect("model");
    {
        let m = model.raw_mut();
        m.opt.integrator = mjtIntegrator::mjINT_IMPLICITFAST as i32;
        m.opt.iterations = 10;
        m.opt.ls_iterations = 20;
    }
    let m = model.raw();
    let c = ConTables::from_model_opts(m, true).expect("tables");
    let mm: Vec<_> = c.pairs.iter().filter(|p| p.kind == KIND_MESH_MESH).cloned().collect();
    println!(
        "{} mesh-mesh pairs {:?}, largest polygon {}, polygons per vertex {}, ccd_iterations {}",
        mm.len(),
        mm.iter().map(|p| (p.plane_geom, p.mesh_geom)).collect::<Vec<_>>(),
        c.npolymax,
        c.ndegmax,
        c.ccd_iterations
    );
    if mm.is_empty() {
        println!("SKIP: no mesh-mesh pairs");
        return;
    }
    let st = match GpuStepper::new(m, n) {
        Ok(s) => s,
        Err(e) => {
            println!("SKIP: {e}");
            return;
        }
    };
    let (nq, nv) = (m.nq as usize, m.nv as usize);
    let mut seed: u64 = 0x9E3779B97F4A7C15;
    let mut urand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let q0: Vec<f64> = (0..nq).map(|i| unsafe { *m.qpos0.add(i) }).collect();
    let mut qs = vec![0f64; n * nq];
    for w in 0..n {
        let q = &mut qs[w * nq..(w + 1) * nq];
        q.copy_from_slice(&q0);
        for j in 0..m.njnt as usize {
            unsafe {
                if *m.jnt_type.add(j) != JNT_HINGE {
                    continue;
                }
                let a = *m.jnt_qposadr.add(j) as usize;
                let (lo, hi) = if *m.jnt_limited.add(j) {
                    (*m.jnt_range.add(2 * j), *m.jnt_range.add(2 * j + 1))
                } else {
                    (-3.14, 3.14)
                };
                let x = lo + (hi - lo) * urand();
                q[a] = q0[a] + scale * (x - q0[a]);
            }
        }
    }
    for (d, s) in st.qpos().iter_mut().zip(&qs) {
        *d = *s as f32;
    }
    st.qvel().iter_mut().for_each(|x| *x = 0.0);
    st.qacc_warm().iter_mut().for_each(|x| *x = 0.0);
    st.ctrl().iter_mut().for_each(|x| *x = 0.0);
    st.step(1);
    let gpu = st.mm_contacts().to_vec();
    let nmm = st.nmm;
    // MuJoCo on the same (float-rounded) poses.
    let d = unsafe { mj_makeData(m) };
    let (mut nmj, mut ngpu, mut cnt_bad, mut hit) = (0usize, 0usize, 0usize, 0usize);
    let (mut dp, mut dn, mut dd, mut sdd) = (0f64, 0f64, 0f64, 0f64);
    let mut shown = 0;
    for w in 0..n {
        unsafe {
            for i in 0..nq {
                *(*d).qpos.add(i) = qs[w * nq + i] as f32 as f64;
            }
            for i in 0..nv {
                *(*d).qvel.add(i) = 0.0;
            }
            mj_fwdPosition(m, d);
        }
        for p in &mm {
            let (g1, g2) = (p.plane_geom, p.mesh_geom);
            let mut mj = Vec::new();
            unsafe {
                for k in 0..(*d).ncon as usize {
                    let ct = &*(*d).contact.add(k);
                    if (ct.geom[0] == g1 && ct.geom[1] == g2) || (ct.geom[0] == g2 && ct.geom[1] == g1) {
                        mj.push(ct);
                    }
                }
            }
            let r = &gpu[(w * nmm + p.mesh as usize) * MM_STRIDE..];
            let ng = r[0] as usize;
            nmj += mj.len();
            ngpu += ng;
            if ng > 0 || !mj.is_empty() {
                hit += 1;
            }
            if ng != mj.len() {
                cnt_bad += 1;
                if shown < 6 {
                    shown += 1;
                    println!(
                        "world {w} pair ({g1},{g2}): MuJoCo {} contacts{}, GPU {}{}",
                        mj.len(),
                        mj.first().map(|c| format!(" (dist {:.3e})", c.dist)).unwrap_or_default(),
                        ng,
                        if ng > 0 { format!(" (dist {:.3e})", r[7]) } else { String::new() }
                    );
                }
                continue;
            }
            for (i, ct) in mj.iter().enumerate() {
                let g = &r[1 + 7 * i..];
                for k in 0..3 {
                    dp = dp.max((ct.pos[k] - g[k] as f64).abs());
                    dn = dn.max((ct.frame[k] - g[3 + k] as f64).abs());
                }
                let e = (ct.dist - g[6] as f64).abs();
                dd = dd.max(e);
                sdd += e;
            }
        }
    }
    unsafe { mj_deleteData(d) };
    let frac = cnt_bad as f64 / hit.max(1) as f64;
    println!(
        "{n} poses (scale {scale}): {hit} pairs in contact, contacts MuJoCo {nmj} GPU {ngpu}, count mismatches {cnt_bad} ({:.2}%)",
        100.0 * frac
    );
    println!(
        "matched contacts: max |pos| {:.2e} m, max |normal| {:.2e}, max |dist| {:.2e} m, mean |dist| {:.2e} m",
        dp,
        dn,
        dd,
        sdd / ngpu.max(1) as f64
    );
    // fp32 vs MuJoCo's fp64: a few count differences on near-ties (face alignment, edge vs face)
    // are expected; depths must agree.
    let mean_dd = sdd / ngpu.max(1) as f64;
    let pass = hit > 0 && frac < 0.03 && mean_dd < 1e-5;
    println!("{}", if pass { "PASS" } else { "FAIL" });
    if let Some(nw) = args.iter().position(|a| a == "--worlds").and_then(|i| args.get(i + 1)).and_then(|x| x.parse::<usize>().ok()) {
        let sb = GpuStepper::new(m, nw).expect("stepper");
        for (w, q) in sb.qpos().chunks_mut(nq).enumerate() {
            let s = &qs[(w % n) * nq..(w % n + 1) * nq];
            for (a, b) in q.iter_mut().zip(s) {
                *a = *b as f32;
            }
        }
        let t_on = (0..5).map(|_| sb.step(1)).fold(f64::MAX, f64::min);
        println!("full substep with geas_mm at {nw} worlds (poses above, about {:.0}% with a self contact): {:.2} ms", 100.0 * hit as f64 / (n * nmm) as f64, t_on * 1e3);
    }
    if !pass {
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {
    println!("SKIP: mm_check needs macOS (Metal)");
}
