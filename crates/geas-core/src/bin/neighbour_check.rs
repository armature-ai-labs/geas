// SPDX-License-Identifier: Apache-2.0
//! Neighbour check: on Geas GPU physics a world's result must have the same bits whatever the
//! other worlds hold (servo kernel, self collisions, front and solver kernels, body randomisation
//! on). Walking task, both servos. The default world count is not a multiple of 32, so the last
//! SIMD group of the one-thread-per-world kernels is partly empty.
//! neighbour_check [--envs 1000] [--warm 40] [--ticks 3]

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
    let (n, warm, ticks) = (get("--envs", 1000), get("--warm", 40), get("--ticks", 3));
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
        // Body randomisation on, at the end of the curriculum, so worlds differ in mass too.
        env.freeze_curriculum_at(1 << 40);
        if let Err(e) = env.enable_gpu() {
            println!("SKIP: GPU physics unavailable: {e}");
            return;
        }
        let (rep, ok) = env.neighbour_check(warm, ticks);
        ok_all &= ok;
        println!("{motor}: {} {rep}", if ok { "PASS" } else { "FAIL" });
    }
    if !ok_all {
        std::process::exit(1);
    }
}

#[cfg(not(all(feature = "gpu", target_os = "macos")))]
fn main() {
    println!("SKIP: neighbour_check needs the gpu feature on macOS");
}
