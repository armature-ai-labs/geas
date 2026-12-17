// SPDX-License-Identifier: Apache-2.0
//! Geas for Mac. The window is a static page (../ui); everything it shows comes from these
//! commands, which read the run folders of a geas workspace and drive the `geas` CLI.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::Serialize;
use serde_json::{json, Value};
use std::fs;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime};

/// The geas workspace, in order: GEAS_WORKSPACE, the folder chosen in the app (settings.json in
/// the app's support folder), else ~/geas.
static WORKSPACE: std::sync::Mutex<Option<(PathBuf, &'static str)>> = std::sync::Mutex::new(None);

fn home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/".into()))
}
fn settings_file() -> PathBuf {
    home().join("Library/Application Support/com.armatureailabs.geas/settings.json")
}
fn is_workspace(p: &Path) -> bool {
    p.join("crates/geas-core/Cargo.toml").is_file()
}
fn resolve_workspace() -> (PathBuf, &'static str) {
    if let Ok(w) = std::env::var("GEAS_WORKSPACE") {
        return (PathBuf::from(w), "GEAS_WORKSPACE");
    }
    if let Some(w) = fs::read_to_string(settings_file())
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v["workspace"].as_str().map(PathBuf::from))
    {
        return (w, "chosen in the app");
    }
    (home().join("geas"), "default")
}
fn workspace() -> PathBuf {
    let mut g = WORKSPACE.lock().unwrap();
    g.get_or_insert_with(resolve_workspace).0.clone()
}
fn allow_runs(app: &tauri::AppHandle) {
    use tauri::Manager;
    let _ = app.asset_protocol_scope().allow_directory(runs_dir(), true);
}

/// Workspace in use, whether it is one, and the app version.
#[tauri::command]
fn workspace_info(app: tauri::AppHandle) -> Value {
    let w = workspace();
    let src = WORKSPACE.lock().unwrap().as_ref().map(|x| x.1).unwrap_or("default");
    json!({ "path": w, "valid": is_workspace(&w), "source": src, "geas_ok": geas_bin().exists(),
            "setup_needed": is_workspace(&w) && !geas_bin().exists(),
            "app_version": app.package_info().version.to_string() })
}

/// Use `path` as the workspace from now on (kept in the app's settings).
#[tauri::command]
fn set_workspace(app: tauri::AppHandle, path: String) -> Result<Value, String> {
    let raw = path.trim();
    let p = if let Some(rest) = raw.strip_prefix("~/") { home().join(rest) } else { PathBuf::from(raw) };
    let p = p.canonicalize().map_err(|_| format!("{} does not exist", p.display()))?;
    if !is_workspace(&p) {
        return Err(format!("{} is not a Geas workspace (no crates/geas-core). Pick the unpacked release folder or a clone of the repo.", p.display()));
    }
    if std::env::var("GEAS_WORKSPACE").is_ok() {
        return Err("GEAS_WORKSPACE is set in the environment and takes precedence; unset it first".into());
    }
    let f = settings_file();
    fs::create_dir_all(f.parent().unwrap()).map_err(|e| e.to_string())?;
    fs::write(&f, serde_json::to_string_pretty(&json!({ "workspace": p })).unwrap()).map_err(|e| e.to_string())?;
    *WORKSPACE.lock().unwrap() = Some((p, "chosen in the app"));
    allow_runs(&app);
    Ok(workspace_info(app))
}
fn runs_dir() -> PathBuf {
    workspace().join("runs")
}
fn geas_bin() -> PathBuf {
    workspace().join("target/release/geas")
}

/// A run name is one folder under runs/: no separators, no parent references.
fn run_path(name: &str) -> Result<PathBuf, String> {
    if name.is_empty() || name.contains('/') || name.contains("..") || name.starts_with('.') {
        return Err(format!("not a run name: {name}"));
    }
    let p = runs_dir().join(name);
    if !p.is_dir() {
        return Err(format!("no such run: {name}"));
    }
    Ok(p)
}

fn read_json(p: &Path) -> Option<Value> {
    serde_json::from_str(&fs::read_to_string(p).ok()?).ok()
}
fn age_s(p: &Path) -> Option<f64> {
    let m = fs::metadata(p).ok()?.modified().ok()?;
    Some(SystemTime::now().duration_since(m).unwrap_or(Duration::ZERO).as_secs_f64())
}
fn mtime_s(p: &Path) -> f64 {
    fs::metadata(p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// One training iteration as logged.
#[derive(Serialize, Clone, Default)]
struct Point {
    it: u32,
    reward: f64,
    len: f64,
    iter_s: f64,
}

/// Progress of a run: from metrics.jsonl (new runs) or parsed from train.log (older ones).
#[derive(Default)]
struct Progress {
    points: Vec<Point>,
    iters: Option<u32>,
    terms: Vec<(String, f64)>,
    elapsed_s: Option<f64>,
    eta_s: Option<f64>,
    done: bool,
}

fn parse_hms(s: &str) -> Option<f64> {
    let v: Vec<f64> = s.trim().split(':').filter_map(|x| x.parse().ok()).collect();
    (v.len() == 3).then(|| v[0] * 3600.0 + v[1] * 60.0 + v[2])
}

fn progress(dir: &Path) -> Progress {
    let mut p = Progress::default();
    let mj = dir.join("metrics.jsonl");
    if let Ok(t) = fs::read_to_string(&mj) {
        for line in t.lines() {
            let Ok(v) = serde_json::from_str::<Value>(line) else { continue };
            let f = |k: &str| v.get(k).and_then(Value::as_f64).unwrap_or(0.0);
            p.points.push(Point { it: f("it") as u32, reward: f("mean_reward"), len: f("mean_len"), iter_s: f("iter_s") });
            p.iters = v.get("iters").and_then(Value::as_u64).map(|x| x as u32);
            p.elapsed_s = v.get("elapsed_s").and_then(Value::as_f64);
            p.eta_s = v.get("eta_s").and_then(Value::as_f64);
            if let Some(o) = v.get("terms").and_then(Value::as_object) {
                p.terms = o.iter().map(|(k, x)| (k.clone(), x.as_f64().unwrap_or(0.0))).collect();
            }
        }
    }
    if let Ok(t) = fs::read_to_string(dir.join("train.log")) {
        let from_log = p.points.is_empty();
        let mut cur = Point::default();
        let mut terms: Vec<(String, f64)> = Vec::new();
        for line in t.lines() {
            let l = line.trim();
            if let Some(r) = l.strip_prefix("Learning iteration ") {
                let mut sp = r.split('/');
                cur = Point { it: sp.next().and_then(|x| x.trim().parse().ok()).unwrap_or(0), ..Default::default() };
                if from_log {
                    p.iters = sp.next().and_then(|x| x.trim().parse().ok());
                }
                terms.clear();
            } else if let Some(r) = l.strip_prefix("Mean reward:") {
                cur.reward = r.trim().parse().unwrap_or(0.0);
            } else if let Some(r) = l.strip_prefix("Mean episode length:") {
                cur.len = r.trim().parse().unwrap_or(0.0);
            } else if let Some(r) = l.strip_prefix("Reward_terms/") {
                if let Some((k, v)) = r.split_once(':') {
                    terms.push((k.to_string(), v.trim().parse().unwrap_or(0.0)));
                }
            } else if let Some(r) = l.strip_prefix("Iteration time:") {
                cur.iter_s = r.trim().trim_end_matches('s').parse().unwrap_or(0.0);
                if from_log {
                    p.points.push(cur.clone());
                    p.terms = terms.clone();
                }
            } else if let Some(r) = l.strip_prefix("Time elapsed:") {
                if from_log {
                    p.elapsed_s = parse_hms(r);
                }
            } else if let Some(r) = l.strip_prefix("ETA:") {
                if from_log {
                    p.eta_s = parse_hms(r);
                }
            } else if l.starts_with("[armature-mlx] done in") {
                p.done = true;
            }
        }
    }
    p
}

fn checkpoints(dir: &Path) -> Vec<u32> {
    let mut v: Vec<u32> = fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| {
                let n = e.ok()?.file_name().into_string().ok()?;
                let r = n.strip_prefix("model_")?;
                r.strip_suffix(".npz").or_else(|| r.strip_suffix(".pt"))?.parse().ok()
            })
            .collect()
        })
        .unwrap_or_default();
    v.sort_unstable();
    v.dedup();
    v
}

/// model_N.npz (MLX runs) or model_N.pt (PyTorch and cloud runs).
fn checkpoint_file(dir: &Path, n: u32) -> Option<PathBuf> {
    ["npz", "pt"].iter().map(|e| dir.join(format!("model_{n}.{e}"))).find(|p| p.exists())
}

/// Simple `key = value` lines of geas.toml's [train] table (strings without quotes).
fn geas_toml(dir: &Path) -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    let Ok(t) = fs::read_to_string(dir.join("geas.toml")) else { return m };
    let mut in_train = false;
    for l in t.lines() {
        let l = l.trim();
        if l.starts_with('[') {
            in_train = l == "[train]";
            continue;
        }
        if !in_train {
            continue;
        }
        if let Some((k, v)) = l.split_once('=') {
            let v = v.trim();
            let val = if let Some(s) = v.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
                json!(s)
            } else if let Ok(n) = v.parse::<i64>() {
                json!(n)
            } else if let Ok(f) = v.parse::<f64>() {
                json!(f)
            } else {
                json!(v)
            };
            m.insert(k.trim().to_string(), val);
        }
    }
    m
}

fn pid_alive(dir: &Path) -> Option<i32> {
    let pid: i32 = fs::read_to_string(dir.join("geas-app.pid")).ok()?.trim().parse().ok()?;
    let ok = Command::new("kill").args(["-0", &pid.to_string()]).stderr(Stdio::null()).status().ok()?.success();
    ok.then_some(pid)
}

/// The newest evaluation of the run (eval_model_N/evaluation.json), with its checkpoint.
fn latest_eval(dir: &Path) -> Option<(u32, PathBuf, Value)> {
    let mut best: Option<(u32, PathBuf, Value)> = None;
    for e in fs::read_dir(dir).ok()?.flatten() {
        let n = e.file_name().into_string().ok()?;
        let Some(it) = n.strip_prefix("eval_model_").and_then(|x| x.parse::<u32>().ok()) else { continue };
        if let Some(v) = read_json(&e.path().join("evaluation.json")) {
            if best.as_ref().map(|b| it > b.0).unwrap_or(true) {
                best = Some((it, e.path(), v));
            }
        }
    }
    best
}

fn summary(dir: &Path, prog: &Progress) -> Value {
    let name = dir.file_name().unwrap().to_string_lossy().to_string();
    let cfg = read_json(&dir.join("train_cfg.json")).unwrap_or(json!({}));
    let gt = geas_toml(dir);
    let mut a = cfg.get("args").cloned().unwrap_or(json!({}));
    // Before train_cfg.json exists (a cloud run brings it back at the end), use geas.toml.
    for k in ["task", "motor", "envs", "seed", "iters", "physics"] {
        if a.get(k).map(|v| v.is_null()).unwrap_or(true) {
            if let Some(v) = gt.get(k) {
                a[k] = v.clone();
            }
        }
    }
    let cloud = read_json(&dir.join("cloud.json"));
    let ck = checkpoints(dir);
    let iters = a.get("iters").and_then(Value::as_u64).map(|x| x as u32).or(prog.iters);
    let last = prog.points.last().map(|p| p.it).or(ck.last().copied());
    let pid = pid_alive(dir);
    let fresh = ["metrics.jsonl", "train.log"].iter().any(|f| age_s(&dir.join(f)).map(|s| s < 45.0).unwrap_or(false));
    let finished = prog.done || match (iters, ck.last()) {
        (Some(n), Some(&c)) => c >= n,
        _ => false,
    };
    let cloud_done = cloud.as_ref().and_then(|c| c["state"].as_str()).map(|x| x.starts_with("finished")).unwrap_or(false);
    let finished = finished || cloud_done;
    let status = if pid.is_some() || (fresh && !finished) {
        "running"
    } else if finished {
        "finished"
    } else if ck.is_empty() && prog.points.is_empty() {
        "empty"
    } else {
        "stopped"
    };
    let duck: Vec<String> = fs::read_dir(dir)
        .map(|rd| rd.flatten().filter_map(|e| e.file_name().into_string().ok()).filter(|n| n.ends_with("-duck.zip")).collect())
        .unwrap_or_default();
    let tail = &prog.points[prog.points.len().saturating_sub(20)..];
    let iter_s = if tail.is_empty() { None } else { Some(tail.iter().map(|p| p.iter_s).sum::<f64>() / tail.len() as f64) };
    let reward = if tail.is_empty() { None } else { Some(tail.iter().map(|p| p.reward).sum::<f64>() / tail.len() as f64) };
    let ev = latest_eval(dir);
    json!({
        "name": name,
        "path": dir,
        "task": a.get("task").or(cfg.get("task")),
        "motor": a.get("motor").or(cfg.get("motor")),
        "envs": a.get("envs"),
        "seed": a.get("seed"),
        "physics": a.get("physics").and_then(Value::as_str).unwrap_or("cpu"),
        "learner": cfg.get("learner"),
        "iters": iters,
        "last_iter": last,
        "status": status,
        "checkpoints": ck,
        "duck_packages": duck,
        "iter_s": iter_s,
        "reward": reward,
        "elapsed_s": prog.elapsed_s,
        "eta_s": if status == "running" { prog.eta_s } else { None },
        "eval": ev.as_ref().map(|(it, p, v)| json!({"checkpoint": it, "dir": p, "result": v})),
        "mtime": mtime_s(dir),
        "cloud": cloud,
        "learner_toml": gt.get("learner"),
    })
}

#[tauri::command]
fn overview() -> Value {
    let mut runs: Vec<Value> = Vec::new();
    if let Ok(rd) = fs::read_dir(runs_dir()) {
        for e in rd.flatten() {
            let p = e.path();
            if !p.is_dir() || !(p.join("train_cfg.json").exists() || p.join("geas.toml").exists()) {
                continue;
            }
            runs.push(summary(&p, &progress(&p)));
        }
    }
    runs.sort_by(|a, b| b["mtime"].as_f64().unwrap_or(0.0).total_cmp(&a["mtime"].as_f64().unwrap_or(0.0)));
    json!({ "workspace": workspace(), "geas_ok": geas_bin().exists(), "runs": runs })
}

#[tauri::command]
fn run_detail(name: String) -> Result<Value, String> {
    let dir = run_path(&name)?;
    let prog = progress(&dir);
    // At most ~400 points for the chart: average in buckets.
    let n = prog.points.len();
    let step = (n / 400).max(1);
    let curve: Vec<Value> = prog
        .points
        .chunks(step)
        .map(|c| {
            let k = c.len() as f64;
            json!([c[0].it, c.iter().map(|p| p.reward).sum::<f64>() / k, c.iter().map(|p| p.len).sum::<f64>() / k])
        })
        .collect();
    let mut terms = prog.terms.clone();
    terms.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    let mut s = summary(&dir, &prog);
    s["curve"] = json!(curve);
    s["terms"] = json!(terms);
    s["config"] = json!(fs::read_to_string(dir.join("geas.toml")).unwrap_or_default());
    Ok(s)
}

const TASKS: [&str; 5] = ["velocity", "standup", "standup-roll", "standup-roll2", "standup-smooth"];
const MOTORS: [&str; 2] = ["hd1910", "xl330"];

/// Start `geas train` in its own process group; output goes to <run>/train.log.
#[tauri::command]
fn start_run(task: String, motor: String, physics: String, envs: u32, iters: u32, seed: u64, cloud: Option<String>, gpu: Option<String>, spot: Option<bool>) -> Result<String, String> {
    let cloud_gpu = match (cloud.as_deref(), gpu) {
        (None | Some(""), _) => None,
        (Some("jarvislabs"), Some(g)) if !g.is_empty() && g.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') => Some(g),
        _ => return Err("cloud runs need jarvislabs and a GPU type".into()),
    };
    if !TASKS.contains(&task.as_str()) || !MOTORS.contains(&motor.as_str()) || !["cpu", "gpu"].contains(&physics.as_str()) {
        return Err("unknown task, servo model or physics".into());
    }
    if !(64..=65536).contains(&envs) || !(1..=100_000).contains(&iters) {
        return Err("robots must be 64 to 65,536 and iterations 1 to 100,000".into());
    }
    if !geas_bin().exists() {
        return Err(format!("geas is not built: run cargo build --release in {}", workspace().display()));
    }
    let stamp = Command::new("date").arg("+%Y-%m-%d_%H-%M-%S").output().map_err(|e| e.to_string())?;
    let stamp = String::from_utf8_lossy(&stamp.stdout).trim().to_string();
    let place = match &cloud_gpu {
        Some(g) => format!("jarvislabs-{}", g.to_lowercase()),
        None => physics.clone(),
    };
    let name = format!("{stamp}_{task}_{motor}_{envs}_{place}_s{seed}");
    let dir = runs_dir().join(&name);
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    // A cloud run brings the box's train.log into the run folder; geas's own messages go to cloud.log.
    let log = fs::File::create(dir.join(if cloud_gpu.is_some() { "cloud.log" } else { "train.log" })).map_err(|e| e.to_string())?;
    let err = log.try_clone().map_err(|e| e.to_string())?;
    let mut cmd = Command::new("caffeinate");
    cmd.args(["-i", "-s"]).arg(geas_bin()).arg("train").args(["--task", &task, "--motor", &motor]);
    match &cloud_gpu {
        Some(g) => {
            cmd.args(["--cloud", "jarvislabs", "--gpu", g, "--yes"]);
            if spot.unwrap_or(false) {
                cmd.arg("--spot");
            }
        }
        None => {
            cmd.args(["--physics", &physics, "--learner", "mlx"]);
        }
    }
    let child = cmd
        .args(["--envs", &envs.to_string(), "--iters", &iters.to_string(), "--seed", &seed.to_string()])
        .arg("--out")
        .arg(&dir)
        .current_dir(workspace())
        .stdin(Stdio::null())
        .stdout(log)
        .stderr(err)
        .process_group(0)
        .spawn()
        .map_err(|e| e.to_string())?;
    fs::write(dir.join("geas-app.pid"), child.id().to_string()).map_err(|e| e.to_string())?;
    Ok(name)
}

/// Stop a run the app started: SIGINT to its whole process group (geas, Python, caffeinate).
#[tauri::command]
fn stop_run(name: String) -> Result<(), String> {
    let dir = run_path(&name)?;
    let pid = pid_alive(&dir).ok_or("this run is not running from the app")?;
    Command::new("kill").args(["-INT", &format!("-{pid}")]).status().map_err(|e| e.to_string())?;
    Ok(())
}

fn run_geas(args: Vec<String>) -> Result<String, String> {
    let out = Command::new(geas_bin()).args(&args).current_dir(workspace()).stdin(Stdio::null()).output().map_err(|e| e.to_string())?;
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    if out.status.success() {
        Ok(text)
    } else {
        Err(text.chars().rev().take(4000).collect::<String>().chars().rev().collect())
    }
}

/// `geas export model_N.npz --duck`: ONNX plus the Armature Duck package, checked by the Studio
/// importer's rules (and robotd's parser when GEAS_DUCK_VALIDATOR is set).
#[tauri::command]
async fn export_duck(name: String, checkpoint: u32) -> Result<Value, String> {
    let dir = run_path(&name)?;
    let ck = checkpoint_file(&dir, checkpoint).ok_or(format!("no checkpoint {checkpoint} in this run"))?;
    let out = tauri::async_runtime::spawn_blocking(move || run_geas(vec!["export".into(), ck.to_string_lossy().into(), "--duck".into()]))
        .await
        .map_err(|e| e.to_string())??;
    let last = out.lines().rev().find_map(|l| serde_json::from_str::<Value>(l).ok().filter(|v| v.get("package").is_some()));
    Ok(json!({ "output": out, "result": last }))
}

/// `geas eval model_N`: scores in our simulator and renders the replay video.
#[tauri::command]
async fn evaluate(name: String, checkpoint: u32) -> Result<Value, String> {
    let dir = run_path(&name)?;
    let ck = checkpoint_file(&dir, checkpoint).ok_or(format!("no checkpoint {checkpoint} in this run"))?;
    let out = tauri::async_runtime::spawn_blocking(move || run_geas(vec!["eval".into(), ck.to_string_lossy().into()]))
        .await
        .map_err(|e| e.to_string())??;
    Ok(json!({ "output": out }))
}

/// The last lines of a run's train.log.
#[tauri::command]
fn log_tail(name: String, lines: usize) -> Result<String, String> {
    let dir = run_path(&name)?;
    let mut t = fs::read_to_string(dir.join("train.log")).unwrap_or_default();
    if let Ok(c) = fs::read_to_string(dir.join("cloud.log")) {
        t = format!("{t}\n---- geas (this Mac) ----\n{c}");
    }
    let v: Vec<&str> = t.lines().collect();
    Ok(v[v.len().saturating_sub(lines.min(400))..].join("\n"))
}

#[tauri::command]
fn system_info() -> Value {
    let sh = |c: &str, a: &[&str]| Command::new(c).args(a).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    let chip = sh("sysctl", &["-n", "machdep.cpu.brand_string"]);
    let mem = sh("sysctl", &["-n", "hw.memsize"]).and_then(|m| m.parse::<f64>().ok()).map(|b| b / 1073741824.0);
    let gpu_cores = sh("system_profiler", &["SPDisplaysDataType"]).and_then(|t| {
        t.lines().find_map(|l| l.trim().strip_prefix("Total Number of Cores:").map(|x| x.trim().to_string()))
    });
    let commit = Command::new("git").args(["rev-parse", "--short", "HEAD"]).current_dir(workspace()).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    json!({ "chip": chip, "memory_gb": mem, "gpu_cores": gpu_cores, "commit": commit, "workspace": workspace(), "geas_ok": geas_bin().exists() })
}

// ---------- cloud GPUs (JarvisLabs, the user's own account) ----------

fn geas_json(args: &[&str]) -> Result<Value, String> {
    let out = run_geas(args.iter().map(|s| s.to_string()).collect())?;
    out.lines().rev().find_map(|l| serde_json::from_str::<Value>(l).ok()).ok_or_else(|| out.chars().take(400).collect())
}

/// Signed in?, balance, Geas instances still running.
#[tauri::command]
async fn cloud_status() -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(|| geas_json(&["cloud", "status", "--json"])).await.map_err(|e| e.to_string())?
}

/// GPU containers with price, vCPUs and this run's estimated minutes and cost.
#[tauri::command]
async fn cloud_gpus(iters: u32, envs: u32) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || geas_json(&["cloud", "gpus", "--json", "--iters", &iters.to_string(), "--envs", &envs.to_string()]))
        .await
        .map_err(|e| e.to_string())?
}

/// Check the API token with JarvisLabs and save it in their CLI's config (not in the app).
#[tauri::command]
async fn cloud_login(token: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        use std::io::Write;
        let mut child = Command::new(geas_bin())
            .args(["cloud", "login", "--token-stdin"])
            .current_dir(workspace())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        child.stdin.as_mut().unwrap().write_all(format!("{}\n", token.trim()).as_bytes()).map_err(|e| e.to_string())?;
        drop(child.stdin.take());
        let out = child.wait_with_output().map_err(|e| e.to_string())?;
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)).trim().to_string();
        if out.status.success() { Ok(text) } else { Err(text) }
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Show a file or folder of the workspace in Finder.
#[tauri::command]
fn reveal(path: String) -> Result<(), String> {
    let p = PathBuf::from(&path);
    if !p.starts_with(workspace()) || path.contains("..") {
        return Err("only files in the geas workspace".into());
    }
    Command::new("open").arg("-R").arg(&p).status().map_err(|e| e.to_string())?;
    Ok(())
}

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            allow_runs(app.handle());
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![overview, run_detail, start_run, stop_run, export_duck, evaluate, log_tail, system_info, reveal, cloud_status, cloud_gpus, cloud_login, workspace_info, set_workspace])
        .run(tauri::generate_context!())
        .expect("error while running Geas");
}
