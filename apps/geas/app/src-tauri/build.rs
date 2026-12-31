fn main() {
    // The commit this build comes from, for Settings > About (GITHUB_SHA in CI, else git).
    let commit = std::env::var("GITHUB_SHA").ok().or_else(|| {
        std::process::Command::new("git").args(["rev-parse", "HEAD"]).output().ok()
            .filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    });
    if let Some(c) = commit.filter(|c| c.len() >= 10) {
        println!("cargo:rustc-env=ARMATURE_COMMIT={}", &c[..10]);
    }
    println!("cargo:rerun-if-env-changed=GITHUB_SHA");
    println!("cargo:rerun-if-changed=../../.git/HEAD");
    // Declare the app's own commands so each window's capability can allow exactly the ones it needs.
    tauri_build::try_build(
        tauri_build::Attributes::new()
            .app_manifest(tauri_build::AppManifest::new().commands(&[
                "stop_all", "stop_duck", "arms_scan", "arms_list", "arm_torque", "arm_lower", "arm_nudge", "arm_measure", "arm_calibrate", "arm_rename", "arm_role", "arms_release", "open_ducks", "open_duck", "app_info", "open_releases",
                "models_overview", "models_route", "models_key_set", "models_key_clear", "models_config_edit", "models_config_check",
                "workspace_info", "set_workspace", "overview", "run_detail", "task_list", "start_run", "stop_run", "export_duck", "evaluate", "log_tail", "system_info", "cloud_status", "cloud_gpus", "cloud_login", "reveal", "serve_models", "serve_env", "serve_hold", "serve_status", "serve_stop", "serve_sim", "serve_start",
            ])),
    )
    .expect("failed to run tauri-build");
}
