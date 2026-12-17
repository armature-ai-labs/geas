// SPDX-License-Identifier: Apache-2.0
//! Reward sensors exported by Geas GPU physics vs mjData (mj_forward at the same state), walking
//! task, both servos, with body randomisation on (end of the curriculum).  sens_check [--envs 1024] [--warm 60]

#[cfg(all(feature = "gpu", target_os = "macos"))]
fn main() {
    use geas_core::bam::{BamCfg, M6Params};
    use geas_core::env::BatchEnv;
    use geas_core::task::{TaskCfg, TaskKind};
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: usize| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .and_then(|x| x.parse().ok())
            .unwrap_or(d)
    };
    let (n, warm) = (get("--envs", 1024), get("--warm", 60));
    let root = env!("CARGO_MANIFEST_DIR").to_string() + "/../..";
    let rb =
        root.clone() + "/third_party/microduck-replica/software/training/src/mjlab_microduck/robot";
    let mut ok_all = true;
    for (motor, params) in [
        ("hd1910", rb.clone() + "/hd1910/1910_m6.json"),
        ("xl330", root.clone() + "/params/xl330_m6.json"),
    ] {
        let p = M6Params::from_json_file(&params).expect("params");
        let mut env = BatchEnv::new(
            &(rb.clone() + "/microduck/scene_walk.xml"),
            p,
            n,
            8,
            TaskCfg::for_kind(TaskKind::Velocity),
            BamCfg::by_name(motor).unwrap(),
            3,
        )
        .expect("env");
        // Body randomisation on, at the end of the curriculum (largest CoM ranges).
        env.freeze_curriculum_at(1 << 40);
        if let Err(e) = env.enable_gpu() {
            // Same rule as the other GPU checks: no usable GPU physics here (for example a
            // virtual GPU on a CI runner) is a skip, not a failure.
            println!("SKIP: GPU physics unavailable: {e}");
            return;
        }
        let (rep, ok) = env.sensor_check(warm);
        ok_all &= ok;
        println!("{motor}: {rep}");
    }
    if !ok_all {
        std::process::exit(1);
    }
}

#[cfg(not(all(feature = "gpu", target_os = "macos")))]
fn main() {
    println!("SKIP: sens_check needs the gpu feature on macOS");
}
