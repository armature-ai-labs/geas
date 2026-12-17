//! B4-a: compare the Rust BAM M6 port against reference cases from the genuine Python BAM.
//! Usage: armature-bam-check <1910_m6.json> <bam_ref.json>
use geas_core::bam::*;
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    q_target: f64,
    q: f64,
    dq: f64,
    q_target_smooth_prev: f64,
    vin: f64,
    drop_gain: f64,
    prev_motor_abs_sum: f64,
    kp_scale: f64,
    kd_scale: f64,
    external: f64,
    prev_actuator: f64,
    friction_scale: f64,
    out_q_target_smooth: f64,
    out_vin_eff: f64,
    out_torque: f64,
    out_frictionloss: f64,
    out_damping: f64,
}
#[derive(Deserialize)]
struct Ref {
    kp_fw: f64,
    dt: f64,
    #[serde(default)]
    motor: String,
    cases: Vec<Case>,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: armature-bam-check <1910_m6.json> <bam_ref.json>");
        std::process::exit(2);
    }
    let p = M6Params::from_json_file(&a[1]).unwrap();
    let r: Ref = serde_json::from_str(&std::fs::read_to_string(&a[2]).unwrap()).unwrap();
    let base = BamCfg::by_name(if r.motor.is_empty() {
        "hd1910"
    } else {
        &r.motor
    })
    .expect("motor");
    let cfg = BamCfg {
        kp_fw: r.kp_fw,
        ..base
    };
    println!("motor: {:?}", cfg.controller);
    let (mut e_t, mut e_f, mut e_q, mut e_v, mut e_d) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut worst_rel = 0.0f64;
    for c in &r.cases {
        let mut s = BamState::new(1, c.vin, c.drop_gain);
        s.prev_motor_torque[0] = c.prev_motor_abs_sum; // only |sum| matters
        s.kp_scale = c.kp_scale;
        s.kd_scale = c.kd_scale;
        s.friction_scale = c.friction_scale;
        s.q_target_smooth[0] = c.q_target_smooth_prev;
        s.goal_reset_pending = false;
        let vin = effective_vin(&cfg, &s);
        let (mut t, mut f) = ([0.0], [0.0]);
        let d = compute(
            &p,
            &cfg,
            &mut s,
            &[c.q_target],
            &[c.q],
            &[c.dq],
            &[c.external],
            &[c.prev_actuator],
            r.dt,
            &mut t,
            &mut f,
        );
        e_t = e_t.max((t[0] - c.out_torque).abs());
        e_f = e_f.max((f[0] - c.out_frictionloss).abs());
        e_q = e_q.max((s.q_target_smooth[0] - c.out_q_target_smooth).abs());
        e_v = e_v.max((vin - c.out_vin_eff).abs());
        e_d = e_d.max((d - c.out_damping).abs());
        if c.out_torque.abs() > 1e-3 {
            worst_rel = worst_rel.max(((t[0] - c.out_torque) / c.out_torque).abs());
        }
    }
    println!("cases: {}", r.cases.len());
    println!("max |error|  torque {e_t:.3e} Nm | frictionloss {e_f:.3e} Nm | goal limiter {e_q:.3e} rad | vin {e_v:.3e} V | damping {e_d:.3e}");
    println!("max relative torque error {worst_rel:.3e}");
    let ok = e_t < 1e-9 && e_f < 1e-9 && e_q < 1e-12 && e_v < 1e-12;
    println!(
        "{}",
        if ok {
            "PASS: Rust BAM M6 matches Python BAM"
        } else {
            "FAIL"
        }
    );
    if !ok {
        std::process::exit(1);
    }
}
