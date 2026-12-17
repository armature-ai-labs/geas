// SPDX-License-Identifier: Apache-2.0
//! Servo model on the GPU (servo_gpu.rs) vs the CPU BAM model (bam::compute), one substep, on
//! random inputs: joint states, previous-substep loads, servo states, delay rings (fixed lag).
//!
//!   servo_check [--worlds 4096]          # both servos (HD-1910 and XL330)

#[cfg(all(feature = "gpu", target_os = "macos"))]
fn main() {
    use geas_core::bam::{BamCfg, BamState, M6Params};
    use geas_core::env::BatchEnv;
    use geas_core::math::Rng;
    use geas_core::servo_gpu::{self, ServoLayout, MAX_LAG};
    use geas_core::task::{TaskCfg, TaskKind};
    use geas_gpu::stepper::{GpuStepper, PreKernel};

    let args: Vec<String> = std::env::args().collect();
    let n: usize = args
        .iter()
        .position(|a| a == "--worlds")
        .and_then(|i| args.get(i + 1))
        .and_then(|x| x.parse().ok())
        .unwrap_or(4096);
    let root = env!("CARGO_MANIFEST_DIR").to_string() + "/../..";
    let rb =
        root.clone() + "/third_party/microduck-replica/software/training/src/mjlab_microduck/robot";
    let mut all_ok = true;
    for (motor, params) in [
        ("hd1910", rb.clone() + "/hd1910/1910_m6.json"),
        ("xl330", root.clone() + "/params/xl330_m6.json"),
    ] {
        let p = M6Params::from_json_file(&params).expect("params");
        let bcfg = BamCfg::by_name(motor).unwrap();
        let cfg = TaskCfg::for_kind(TaskKind::Velocity);
        let env = BatchEnv::new(
            &(rb.clone() + "/microduck/scene_walk.xml"),
            p.clone(),
            1,
            1,
            cfg.clone(),
            bcfg.clone(),
            1,
        )
        .expect("env");
        let lay = &env.layout;
        let m = unsafe { &*env.base_model_ptr() };
        let (nq, nv, nu, nj) = (m.nq as usize, m.nv as usize, m.nu as usize, lay.nj);
        const LAG: usize = 4;
        let src = servo_gpu::source(&p, &bcfg, lay, &cfg, nq, nv, nu, 3 * nv, Some((LAG, LAG)));
        let svl = ServoLayout::new(nj);
        let st = match GpuStepper::with_pre(
            m,
            n,
            Some(PreKernel {
                src: &src,
                kernel: servo_gpu::KERNEL,
                state_floats: svl.floats,
            }),
        ) {
            Ok(st) => st,
            Err(e) => {
                // No usable GPU physics here (for example a CI runner's virtual GPU): skip.
                println!("{motor}: SKIP: GPU physics unavailable: {e}");
                return;
            }
        };
        let mut r = Rng::seeded(7);
        let (q, v, aux, s) = (st.qpos(), st.qvel(), st.aux_mut(), st.pre_state());
        let qpos0: Vec<f32> = q[..nq].to_vec();
        for w in 0..n {
            for i in 0..nq {
                q[w * nq + i] = qpos0[i];
            }
            for j in 0..nj {
                q[w * nq + lay.qadr[j]] = (lay.default_pos[j] + r.uniform(-0.6, 0.6)) as f32;
            }
            for i in 0..nv {
                v[w * nv + i] = r.uniform(-6.0, 6.0) as f32;
            }
            for i in 0..3 * nv {
                aux[w * 3 * nv + i] = r.uniform(-1.0, 1.0) as f32;
            }
            let sw = &mut s[w * svl.floats..(w + 1) * svl.floats];
            sw[servo_gpu::S_HEAD] = r.int_incl(0, MAX_LAG) as f32;
            sw[servo_gpu::S_RNG] = f32::from_bits((r.next_u64() as u32) | 1);
            sw[servo_gpu::S_PENDING] = if r.f64() < 0.2 { 1.0 } else { 0.0 };
            sw[servo_gpu::S_VIN] = r.uniform(bcfg.vin_range.0, bcfg.vin_range.1) as f32;
            sw[servo_gpu::S_DROP] =
                r.uniform(bcfg.vin_drop_gain_range.0, bcfg.vin_drop_gain_range.1) as f32;
            sw[servo_gpu::S_KP] = r.uniform(0.9, 1.1) as f32;
            sw[servo_gpu::S_KD] = r.uniform(0.9, 1.1) as f32;
            sw[servo_gpu::S_FSC] = r.uniform(cfg.friction_scale.0, cfg.friction_scale.1) as f32;
            for j in 0..nj {
                sw[servo_gpu::S_QS + j] = (lay.default_pos[j] + r.uniform(-0.6, 0.6)) as f32;
                sw[svl.prev + j] = r.uniform(-1.5, 1.5) as f32;
                sw[svl.target + j] = (lay.default_pos[j] + r.uniform(-0.6, 0.6)) as f32;
                for k in 0..=MAX_LAG {
                    sw[svl.ring + k * nj + j] = (lay.default_pos[j] + r.uniform(-0.6, 0.6)) as f32;
                }
            }
        }
        // CPU reference from the same inputs (read before the kernel overwrites the state).
        let mut want = vec![(0.0f64, 0.0f64); n * nj];
        let mut want_state = vec![(0.0f64, 0.0f64); n * nj];
        for w in 0..n {
            let sw = &s[w * svl.floats..(w + 1) * svl.floats];
            let head = (sw[servo_gpu::S_HEAD] as usize + 1) % (MAX_LAG + 1);
            let slot = (head + MAX_LAG + 1 - LAG) % (MAX_LAG + 1);
            let mut bs = BamState::new(
                nj,
                sw[servo_gpu::S_VIN] as f64,
                sw[servo_gpu::S_DROP] as f64,
            );
            bs.kp_scale = sw[servo_gpu::S_KP] as f64;
            bs.kd_scale = sw[servo_gpu::S_KD] as f64;
            bs.friction_scale = sw[servo_gpu::S_FSC] as f64;
            bs.goal_reset_pending = sw[servo_gpu::S_PENDING] != 0.0;
            let (mut lagged, mut qj, mut dqj, mut ext, mut pa) = (
                vec![0.0; nj],
                vec![0.0; nj],
                vec![0.0; nj],
                vec![0.0; nj],
                vec![0.0; nj],
            );
            for j in 0..nj {
                bs.q_target_smooth[j] = sw[servo_gpu::S_QS + j] as f64;
                bs.prev_motor_torque[j] = sw[svl.prev + j] as f64;
                // The slot just written holds this tick's target.
                lagged[j] = if slot == head {
                    sw[svl.target + j]
                } else {
                    sw[svl.ring + slot * nj + j]
                } as f64;
                let (qa, da) = (lay.qadr[j], lay.dadr[j]);
                qj[j] = q[w * nq + qa] as f64;
                dqj[j] = v[w * nv + da] as f64;
                ext[j] = -(aux[w * 3 * nv + da] as f64) + aux[w * 3 * nv + 2 * nv + da] as f64;
                pa[j] = aux[w * 3 * nv + nv + da] as f64;
            }
            let (mut tq, mut fl) = (vec![0.0; nj], vec![0.0; nj]);
            geas_core::bam::compute(
                &p,
                &bcfg,
                &mut bs,
                &lagged,
                &qj,
                &dqj,
                &ext,
                &pa,
                cfg.timestep,
                &mut tq,
                &mut fl,
            );
            for j in 0..nj {
                want[w * nj + j] = (tq[j], fl[j]);
                want_state[w * nj + j] = (bs.q_target_smooth[j], bs.prev_motor_torque[j]);
            }
        }
        st.run_pre_only();
        let (c, d, s) = (st.ctrl(), st.dofp(), st.pre_state());
        let (mut et, mut ef, mut es, mut ed, mut tmax) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for w in 0..n {
            for j in 0..nj {
                let (tq, fl) = want[w * nj + j];
                let da = lay.dadr[j];
                tmax = tmax.max(tq.abs());
                et = et.max((c[w * nu + lay.act_of_joint[j]] as f64 - tq).abs());
                ef = ef.max((d[w * 3 * nv + 2 * nv + da] as f64 - fl).abs() / fl.abs().max(1e-3));
                ed = ed.max((d[w * 3 * nv + da] as f64 - p.friction_viscous).abs());
                let (qs, pt) = want_state[w * nj + j];
                es = es
                    .max((s[w * svl.floats + servo_gpu::S_QS + j] as f64 - qs).abs())
                    .max((s[w * svl.floats + svl.prev + j] as f64 - pt).abs());
            }
        }
        let ok = et < 1e-4 * tmax.max(1.0) && ef < 1e-4 && ed < 1e-6 && es < 1e-4 * tmax.max(1.0);
        all_ok &= ok;
        println!(
            "{motor}: {n} worlds x {nj} joints, torque max |err| {et:.2e} N m (largest torque {tmax:.2}), friction loss max rel err {ef:.2e}, damping err {ed:.1e}, state err {es:.2e}  {}",
            if ok { "PASS" } else { "FAIL" }
        );
    }
    if !all_ok {
        std::process::exit(1);
    }
}

#[cfg(not(all(feature = "gpu", target_os = "macos")))]
fn main() {
    println!("SKIP: servo_check needs the gpu feature on macOS");
}
