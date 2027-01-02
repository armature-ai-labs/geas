fn main() {
    // The commit this build comes from, for Settings > About (GITHUB_SHA in CI, GEAS_COMMIT from scripts/mac-app.sh, else git).
    let commit = std::env::var("GITHUB_SHA").or_else(|_| std::env::var("GEAS_COMMIT")).ok().or_else(|| {
        std::process::Command::new("git").args(["rev-parse", "HEAD"]).output().ok()
            .filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    });
    if let Some(c) = commit.filter(|c| c.len() >= 10) {
        println!("cargo:rustc-env=ARMATURE_COMMIT={}", &c[..10]);
    }
    // When: UTC, to the second.
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (y, m, d) = date(t / 86_400);
    println!("cargo:rustc-env=ARMATURE_BUILT={y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", t / 3600 % 24, t / 60 % 60, t % 60);
    println!("cargo:rerun-if-env-changed=GITHUB_SHA");
    println!("cargo:rerun-if-env-changed=ARMATURE_RELEASE_TAG"); // set by the Release workflow
    println!("cargo:rerun-if-env-changed=GEAS_VERSION"); // set by scripts/mac-app.sh
    println!("cargo:rerun-if-env-changed=GEAS_COMMIT");
    // Declare the app's own commands so each window's capability can allow exactly the ones it needs.
    tauri_build::try_build(
        tauri_build::Attributes::new()
            .app_manifest(tauri_build::AppManifest::new().commands(&[
                "stop_all", "stop_duck", "arms_scan", "arms_list", "arm_torque", "arm_lower", "arm_nudge", "arm_measure", "arm_calibrate", "arm_rename", "arm_role", "arms_release", "open_ducks", "open_duck", "app_info", "open_releases",
                "models_overview", "models_route", "models_key_set", "models_key_clear", "models_config_edit", "models_config_check",
                "workspace_info", "set_workspace", "overview", "run_detail", "task_list", "start_run", "stop_run", "export_duck", "evaluate", "log_tail", "system_info", "cloud_status", "cloud_gpus", "cloud_login", "reveal", "serve_models", "serve_env", "serve_hold", "serve_status", "serve_stop", "serve_sim", "serve_start",
                "operate_open", "operate_send",
            ])),
    )
    .expect("failed to run tauri-build");
}

/// Year, month and day of a day count from 1 January 1970.
fn date(mut days: u64) -> (u64, u64, u64) {
    let leap = |y: u64| y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let mut y = 1970;
    while days >= 365 + u64::from(leap(y)) {
        days -= 365 + u64::from(leap(y));
        y += 1;
    }
    let mut m = 1;
    for len in [31, 28 + u64::from(leap(y)), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] {
        if days < len {
            break;
        }
        days -= len;
        m += 1;
    }
    (y, m, days + 1)
}
