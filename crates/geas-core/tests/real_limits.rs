// SPDX-License-Identifier: Apache-2.0
//! `TaskCfg::real_limits` (task `velocity-real`) holds joint targets inside the real duck's limits.

use std::path::Path;

use geas_core::bam::{BamCfg, M6Params};
use geas_core::env::BatchEnv;
use geas_core::task::{TaskCfg, HOME};

/// The robot's state after half a second of asking one joint for the same target every tick.
fn run(real_limits: bool, joint: &str, action: f32) -> Option<Vec<f64>> {
    let robot = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../third_party/microduck-replica/software/training/src/mjlab_microduck/robot");
    if !robot.is_dir() {
        assert!(std::env::var_os("CI").is_none(), "CI must fetch the microDuck model");
        eprintln!("skipped: the microDuck model is not here (run scripts/setup.sh)");
        return None;
    }
    let mut env = BatchEnv::new(
        &robot.join("microduck/scene_walk.xml").to_string_lossy(),
        M6Params::from_json_file(&robot.join("hd1910/1910_m6.json").to_string_lossy()).unwrap(),
        1,
        1,
        TaskCfg { real_limits, ..TaskCfg::default() },
        BamCfg::by_name("hd1910").unwrap(),
        3,
    )
    .unwrap();
    let mut a = vec![0.0f32; HOME.len()];
    a[HOME.iter().position(|h| h.0 == joint).unwrap()] = action;
    for _ in 0..25 {
        env.step(&a);
    }
    let mut q = vec![0.0; env.nq()];
    assert!(env.env_qpos(0, &mut q));
    Some(q)
}

#[test]
fn a_target_past_the_real_limit_acts_like_the_limit() {
    assert!(TaskCfg::for_name("velocity-real").unwrap().real_limits);
    assert!(!TaskCfg::for_name("velocity").unwrap().real_limits);
    // Head roll stops at 0.349 rad on a real duck and at 0.436 in the model.
    let Some(just_past) = run(true, "head_roll", 0.36) else { return };
    assert_eq!(run(true, "head_roll", 3.0).unwrap(), just_past);
    assert_ne!(run(false, "head_roll", 3.0).unwrap(), run(false, "head_roll", 0.36).unwrap());
    // Inside the limits nothing changes.
    assert_eq!(run(true, "head_roll", 0.2).unwrap(), run(false, "head_roll", 0.2).unwrap());
}
