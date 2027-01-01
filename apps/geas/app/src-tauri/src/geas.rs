// SPDX-License-Identifier: Apache-2.0
//! Training, runs, deploying and serving, moved in from the first Geas app (apps/geas-desktop) on
//! 20 Dec 2026. These commands read the run folders of a geas workspace and drive the `geas` CLI;
//! the screens are ui/geas.js. Unix only (macOS and Linux), like the CLI they drive.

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
pub(crate) fn workspace() -> PathBuf {
    let mut g = WORKSPACE.lock().unwrap();
    g.get_or_insert_with(resolve_workspace).0.clone()
}
pub fn allow_runs(app: &tauri::AppHandle) {
    use tauri::Manager;
    let _ = app.asset_protocol_scope().allow_directory(runs_dir(), true);
}

/// Workspace in use, whether it is one, and the app version.
#[tauri::command]
pub fn workspace_info(app: tauri::AppHandle) -> Value {
    let w = workspace();
    let src = WORKSPACE.lock().unwrap().as_ref().map(|x| x.1).unwrap_or("default");
    json!({ "path": w, "valid": is_workspace(&w), "source": src, "geas_ok": geas_bin().exists(),
            "setup_needed": is_workspace(&w) && !geas_bin().exists(),
            "app_version": app.package_info().version.to_string() })
}

/// Use `path` as the workspace from now on (kept in the app's settings).
#[tauri::command]
pub fn set_workspace(app: tauri::AppHandle, path: String) -> Result<Value, String> {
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
pub(crate) fn geas_bin() -> PathBuf {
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
    let kept = kept_task(dir).unwrap_or(json!({}));
    json!({
        "name": name,
        "path": dir,
        "task": kept.get("name").or(a.get("task")).or(cfg.get("task")),
        "task_title": kept.get("title"),
        "task_kind": kept.get("kind"),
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
pub fn overview() -> Value {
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
pub fn run_detail(name: String) -> Result<Value, String> {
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

/// What a robot can be taught: the tasks that come with Geas and the workspace's own (projects/<name>).
/// One whose file is wrong has "error" and "file" instead.
#[tauri::command(async)]
pub fn task_list() -> Result<Value, String> {
    let out = Command::new(geas_bin())
        .args(["tasks", "list", "--json"])
        .current_dir(workspace())
        .output()
        .map_err(|e| format!("could not run geas: {e}"))?;
    if !out.status.success() {
        return Err("The geas in this workspace is older than the app: update the workspace and build it again".into());
    }
    serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())
}

/// Name, title and kind of the task kept in a run folder (task.toml, written by `geas train`).
fn kept_task(dir: &Path) -> Option<Value> {
    let text = fs::read_to_string(dir.join("task.toml")).ok()?;
    let mut t = json!({});
    for l in text.lines().take_while(|l| !l.starts_with('[')) {
        if let Some((k, v)) = l.split_once(" = ") {
            if let Ok(v) = serde_json::from_str::<Value>(v) {
                t[k] = v;
            }
        }
    }
    t["name"].is_string().then_some(t)
}

const MOTORS: [&str; 2] = ["hd1910", "xl330"];

/// Start `geas train` in its own process group; output goes to <run>/train.log.
#[tauri::command]
pub fn start_run(task: String, motor: String, physics: String, envs: u32, iters: u32, seed: u64, cloud: Option<String>, gpu: Option<String>, spot: Option<bool>) -> Result<String, String> {
    let cloud_gpu = match (cloud.as_deref(), gpu) {
        (None | Some(""), _) => None,
        (Some("jarvislabs"), Some(g)) if !g.is_empty() && g.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') => Some(g),
        _ => return Err("cloud runs need jarvislabs and a GPU type".into()),
    };
    let known = task_list()?;
    let Some(picked) = known.as_array().into_iter().flatten().find(|t| t["name"] == task.as_str()) else {
        return Err(format!("there is no task {task}"));
    };
    let task_arg = picked["file"].as_str().unwrap_or(&task).to_string();
    if !MOTORS.contains(&motor.as_str()) || !["cpu", "gpu"].contains(&physics.as_str()) {
        return Err("unknown servo model or physics".into());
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
    cmd.args(["-i", "-s"]).arg(geas_bin()).arg("train").args(["--task", &task_arg, "--motor", &motor]);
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
    fs::write(dir.join("geas-app.pid"), reap(child).to_string()).map_err(|e| e.to_string())?;
    Ok(name)
}

/// Stop a run the app started: SIGINT to its whole process group (geas, Python, caffeinate).
#[tauri::command]
pub fn stop_run(name: String) -> Result<(), String> {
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
pub async fn export_duck(name: String, checkpoint: u32) -> Result<Value, String> {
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
pub async fn evaluate(name: String, checkpoint: u32) -> Result<Value, String> {
    let dir = run_path(&name)?;
    let ck = checkpoint_file(&dir, checkpoint).ok_or(format!("no checkpoint {checkpoint} in this run"))?;
    let out = tauri::async_runtime::spawn_blocking(move || run_geas(vec!["eval".into(), ck.to_string_lossy().into()]))
        .await
        .map_err(|e| e.to_string())??;
    Ok(json!({ "output": out }))
}

/// The last lines of a run's train.log.
#[tauri::command]
pub fn log_tail(name: String, lines: usize) -> Result<String, String> {
    let dir = run_path(&name)?;
    let mut t = fs::read_to_string(dir.join("train.log")).unwrap_or_default();
    if let Ok(c) = fs::read_to_string(dir.join("cloud.log")) {
        t = format!("{t}\n---- geas (this Mac) ----\n{c}");
    }
    let v: Vec<&str> = t.lines().collect();
    Ok(v[v.len().saturating_sub(lines.min(400))..].join("\n"))
}

#[tauri::command]
pub fn system_info() -> Value {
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
pub async fn cloud_status() -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(|| geas_json(&["cloud", "status", "--json"])).await.map_err(|e| e.to_string())?
}

/// GPU containers with price, vCPUs and this run's estimated minutes and cost.
#[tauri::command]
pub async fn cloud_gpus(iters: u32, envs: u32) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || geas_json(&["cloud", "gpus", "--json", "--iters", &iters.to_string(), "--envs", &envs.to_string()]))
        .await
        .map_err(|e| e.to_string())?
}

/// Check the API token with JarvisLabs and save it in their CLI's config (not in the app).
#[tauri::command]
pub async fn cloud_login(token: String) -> Result<String, String> {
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
pub fn reveal(path: String) -> Result<(), String> {
    let p = PathBuf::from(&path);
    if !p.starts_with(workspace()) || path.contains("..") {
        return Err("only files in the geas workspace".into());
    }
    Command::new("open").arg("-R").arg(&p).status().map_err(|e| e.to_string())?;
    Ok(())
}

// ---------- serve (`geas serve`: SmolVLA for LeRobot robot clients) ----------

fn serve_dir() -> PathBuf {
    runs_dir().join("serve")
}
fn serve_current() -> Option<Value> {
    fs::read_to_string(serve_dir().join("current.json")).ok().and_then(|t| serde_json::from_str(&t).ok())
}
fn pid_running(pid: u64) -> bool {
    Command::new("kill").args(["-0", &pid.to_string()]).stderr(Stdio::null()).status().map(|s| s.success()).unwrap_or(false)
}
/// Is this port free? Nothing may answer on it over IPv4 or IPv6 (Docker, for one, listens on
/// every address, and a client reaching it would wait for a reply forever), and we must be able to
/// listen on it.
fn port_free(port: u16, all: bool) -> bool {
    use std::net::{SocketAddr, TcpListener, TcpStream};
    let answers = |a: &str| a.parse::<SocketAddr>().ok()
        .map(|sa| TcpStream::connect_timeout(&sa, Duration::from_millis(150)).is_ok()).unwrap_or(false);
    if answers(&format!("127.0.0.1:{port}")) || answers(&format!("[::1]:{port}")) {
        return false;
    }
    TcpListener::bind((if all { "0.0.0.0" } else { "127.0.0.1" }, port)).is_ok()
}
/// Wait for a child process on a thread of its own, so it is reaped when it exits (an unreaped child
/// stays a zombie, and `kill -0` would still report it as running).
fn reap(mut child: std::process::Child) -> u32 {
    let id = child.id();
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    id
}
fn safe_name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 40 && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// SmolVLA checkpoints on this Mac: the workspace's and its parent's models/ folders, GEAS_MODELS,
/// and the Hugging Face cache.
#[tauri::command]
pub fn serve_models() -> Value {
    let mut dirs: Vec<(PathBuf, Option<String>)> = Vec::new();
    let mut roots = vec![workspace().join("models")];
    if let Some(p) = workspace().parent() {
        roots.push(p.join("models"));
    }
    if let Ok(m) = std::env::var("GEAS_MODELS") {
        roots.push(PathBuf::from(m));
    }
    for r in roots {
        if let Ok(rd) = fs::read_dir(&r) {
            for e in rd.flatten() {
                let p = e.path();
                // A model folder, or a folder of model folders (models/pi05/base).
                if !p.join("config.json").is_file() {
                    if let Ok(sub) = fs::read_dir(&p) {
                        dirs.extend(sub.flatten().map(|s| (s.path(), None)));
                    }
                }
                dirs.push((p, None));
            }
        }
    }
    if let Ok(rd) = fs::read_dir(home().join(".cache/huggingface/hub")) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().to_string();
            let Some(id) = n.strip_prefix("models--") else { continue };
            let id = id.replacen("--", "/", 1);
            if let Ok(snaps) = fs::read_dir(e.path().join("snapshots")) {
                for s in snaps.flatten() {
                    dirs.push((s.path(), Some(id.clone())));
                }
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for (d, hf) in dirs {
        let Ok(t) = fs::read_to_string(d.join("config.json")) else { continue };
        let Ok(c) = serde_json::from_str::<Value>(&t) else { continue };
        let kind = c["type"].as_str().unwrap_or("");
        if !["smolvla", "pi0", "pi05"].contains(&kind) {
            continue;
        }
        // pi0.5 runs in Rust on ggml from a converted GGUF: it needs the checkpoint's small files
        // (config, processors) and a GGUF, not the original weights. The others need their weights.
        let gguf = if kind == "pi05" { pi05_gguf(&d) } else { None };
        if if kind == "pi05" { gguf.is_none() } else { !d.join("model.safetensors").is_file() } {
            continue;
        }
        let real = d.canonicalize().unwrap_or(d.clone());
        if !seen.insert(real.clone()) {
            continue;
        }
        let feats = c["input_features"].as_object().cloned().unwrap_or_default();
        let cams: Vec<String> = feats
            .iter()
            .filter(|(_, f)| f["type"].as_str() == Some("VISUAL"))
            .map(|(k, _)| k.trim_start_matches("observation.images.").to_string())
            .collect();
        let size = fs::metadata(gguf.unwrap_or_else(|| real.join("model.safetensors"))).map(|m| m.len()).unwrap_or(0);
        out.push(json!({
            "name": hf.clone().unwrap_or_else(|| {
                let n = d.file_name().unwrap_or_default().to_string_lossy().to_string();
                let parent = d.parent().and_then(|p| p.file_name()).map(|p| p.to_string_lossy().to_string());
                match parent { Some(p) if p != "models" => format!("{p}/{n}"), _ => n }
            }),
            "path": real, "hf": hf.is_some(), "cameras": cams, "kind": kind,
            "joints": feats.get("observation.state").and_then(|f| f["shape"][0].as_u64()),
            "actions": c["output_features"]["action"]["shape"][0], "chunk": c["chunk_size"],
            "size_mb": (size as f64 / 1048576.0).round(),
        }));
    }
    Value::Array(out)
}

/// The GGUF that `geas serve` would use for a pi0.5 checkpoint (same order as python/geas_vla/pi05.py).
fn pi05_gguf(ck: &Path) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("GEAS_PI05_GGUF") {
        return Some(PathBuf::from(p));
    }
    for dir in [ck.to_path_buf(), ck.join("gguf"), ck.parent().map(|p| p.join("gguf")).unwrap_or_default()] {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "gguf")).collect();
        files.sort();
        if let Some(f) = files.iter().find(|f| f.to_string_lossy().contains("f16")).or(files.first()) {
            return Some(f.clone());
        }
    }
    None
}

/// Is the serve environment set up (.venv-serve with LeRobot and MLX)?
#[tauri::command]
pub fn serve_env() -> Value {
    let venv = workspace().join(".venv-serve");
    let ver = |pkg: &str| -> Option<String> {
        let lib = fs::read_dir(venv.join("lib")).ok()?.flatten().next()?.path().join("site-packages");
        fs::read_dir(lib).ok()?.flatten().find_map(|e| {
            let n = e.file_name().to_string_lossy().to_string();
            n.strip_prefix(&format!("{pkg}-")).and_then(|r| r.strip_suffix(".dist-info")).map(String::from)
        })
    };
    let (lerobot, mlx) = (ver("lerobot"), ver("mlx"));
    let free = [8080u16, 8090, 8091, 8092, 8097, 8098, 8099, 18080].into_iter().find(|p| port_free(*p, false));
    json!({ "python": venv.join("bin/python").is_file(), "lerobot": lerobot, "mlx": mlx,
            "setup": "scripts/setup.sh --serve", "free_port": free })
}

/// Start `geas serve` in its own process group; status, log and latency log go to runs/serve/.
#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub fn serve_start(model: String, dtype: String, port: u16, fps: u32, allow_remote: bool, rename: Vec<(String, String)>,
               limits: Option<bool>, max_speed: Option<f64>, max_jump: Option<f64>) -> Result<Value, String> {
    if let Some(c) = serve_current() {
        if c["pid"].as_u64().map(pid_running).unwrap_or(false) && !c["stopped"].as_bool().unwrap_or(false) {
            return Err("a model is already being served; stop it first".into());
        }
    }
    if !["float16", "bfloat16", "float32"].contains(&dtype.as_str()) {
        return Err("precision must be float16, bfloat16 or float32".into());
    }
    if port < 1024 || !(1..=200).contains(&fps) {
        return Err("port must be 1024 to 65535 and the control rate 1 to 200 Hz".into());
    }
    let limits = limits.unwrap_or(true);
    for (name, v) in [("max speed", max_speed), ("first-step jump", max_jump)] {
        if let Some(v) = v {
            if !(v.is_finite() && v > 0.0 && v <= 10_000.0) {
                return Err(format!("{name} must be a positive number"));
            }
        }
    }
    if !port_free(port, allow_remote) {
        return Err(format!("port {port} is in use by another program on this Mac; pick another port"));
    }
    let mp = PathBuf::from(&model).canonicalize().map_err(|_| format!("{model} not found"))?;
    if !mp.join("config.json").is_file() {
        return Err(format!("{} is not a model folder", mp.display()));
    }
    let kind = fs::read_to_string(mp.join("config.json")).ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|c| c["type"].as_str().map(String::from))
        .unwrap_or_else(|| "smolvla".into());
    let mut pairs = Vec::new();
    for (a, b) in &rename {
        if a.trim().is_empty() {
            continue;
        }
        if !safe_name(a.trim()) || !safe_name(b.trim()) {
            return Err("camera names may only use letters, digits, - and _".into());
        }
        pairs.push(format!("{}={}", a.trim(), b.trim()));
    }
    if !geas_bin().exists() {
        return Err(format!("geas is not built: run scripts/setup.sh in {}", workspace().display()));
    }
    let dir = serve_dir();
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let stamp = Command::new("date").arg("+%Y-%m-%d_%H-%M-%S").output().map_err(|e| e.to_string())?;
    let stamp = String::from_utf8_lossy(&stamp.stdout).trim().to_string();
    let (log, status, latency) = (dir.join(format!("{stamp}.log")), dir.join(format!("{stamp}.status.json")), dir.join(format!("{stamp}.latency.jsonl")));
    let out = fs::File::create(&log).map_err(|e| e.to_string())?;
    let err = out.try_clone().map_err(|e| e.to_string())?;
    let mut cmd = Command::new(geas_bin());
    cmd.arg("serve").arg("--model").arg(&mp).args(["--dtype", &dtype, "--port", &port.to_string(), "--fps", &fps.to_string()])
        .arg("--latency-log").arg(&latency).arg("--status-file").arg(&status);
    if !pairs.is_empty() {
        cmd.args(["--rename", &pairs.join(",")]);
    }
    if allow_remote {
        cmd.args(["--host", "0.0.0.0", "--allow-remote"]);
    }
    if limits {
        if let Some(v) = max_speed {
            cmd.args(["--max-speed", &v.to_string()]);
        }
        if let Some(v) = max_jump {
            cmd.args(["--max-jump", &v.to_string()]);
        }
    } else {
        cmd.arg("--no-limits");
    }
    // Hold switch for the arm (see serve_hold); always starts released.
    let hold = dir.join("hold");
    let _ = fs::remove_file(&hold);
    cmd.arg("--hold-file").arg(&hold);
    let child = cmd.current_dir(workspace()).stdin(Stdio::null()).stdout(out).stderr(err).process_group(0).spawn().map_err(|e| e.to_string())?;
    let pid = reap(child);
    let cur = json!({ "pid": pid, "started": SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0),
                      "log": log, "status": status, "latency": latency, "model": mp, "dtype": dtype, "port": port, "fps": fps,
                      "allow_remote": allow_remote, "rename": rename, "stopped": false, "kind": kind,
                      "limits": limits, "max_speed": max_speed, "max_jump": max_jump, "hold_file": hold });
    fs::write(dir.join("current.json"), serde_json::to_string_pretty(&cur).unwrap()).map_err(|e| e.to_string())?;
    Ok(serve_status())
}

/// Hold the arm (every chunk repeats the observed joint positions) or release it.
#[tauri::command]
pub fn serve_hold(on: bool) -> Result<Value, String> {
    let cur = serve_current().ok_or("nothing is being served")?;
    let p = cur["hold_file"].as_str().map(PathBuf::from).unwrap_or_else(|| serve_dir().join("hold"));
    if on {
        fs::write(&p, b"hold\n").map_err(|e| e.to_string())?;
    } else if p.exists() {
        fs::remove_file(&p).map_err(|e| e.to_string())?;
    }
    Ok(serve_status())
}

fn tail_text(p: &Path, max: u64) -> String {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = fs::File::open(p) else { return String::new() };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let _ = f.seek(SeekFrom::Start(len.saturating_sub(max)));
    let mut s = String::new();
    let _ = f.read_to_string(&mut s);
    if len > max {
        s = s.split_once('\n').map(|x| x.1.to_string()).unwrap_or_default();
    }
    s
}

/// Server state, counters, latency stats (last 100 chunks), the last 60 round trips, log tail.
#[tauri::command]
pub fn serve_status() -> Value {
    let Some(cur) = serve_current() else { return json!({ "running": false }) };
    let running = !cur["stopped"].as_bool().unwrap_or(false) && cur["pid"].as_u64().map(pid_running).unwrap_or(false);
    let st: Value = cur["status"].as_str().and_then(|p| fs::read_to_string(p).ok()).and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    let remote = cur["allow_remote"].as_bool().unwrap_or(false);
    let rows: Vec<Value> = cur["latency"].as_str().map(|p| tail_text(Path::new(p), 256 * 1024)).unwrap_or_default()
        .lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    // Round trip as the client sees it: the client's timestamp to chunk ready (same clock when local).
    let rt_key = if remote { "receive_to_chunk_ms" } else { "client_to_chunk_ms" };
    let last: Vec<&Value> = rows.iter().rev().take(100).collect();
    let pick = |k: &str| -> Vec<f64> { let mut v: Vec<f64> = last.iter().filter_map(|r| r[k].as_f64()).collect(); v.sort_by(|a, b| a.total_cmp(b)); v };
    let q = |v: &Vec<f64>, f: f64| -> Option<f64> { (!v.is_empty()).then(|| v[((v.len() - 1) as f64 * f).round() as usize]) };
    let (inf, rt, srv) = (pick("inference_ms"), pick(rt_key), pick("receive_to_chunk_ms"));
    let series: Vec<f64> = rows.iter().rev().take(60).filter_map(|r| r[rt_key].as_f64()).collect::<Vec<_>>().into_iter().rev().collect();
    let lan = if remote {
        ["en0", "en1"].iter().find_map(|i| Command::new("ipconfig").args(["getifaddr", i]).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).filter(|s| !s.is_empty()))
    } else {
        None
    };
    let log: Vec<String> = cur["log"].as_str().map(|p| tail_text(Path::new(p), 16 * 1024)).unwrap_or_default().lines().rev().take(40).map(String::from).collect::<Vec<_>>().into_iter().rev().collect();
    json!({
        "running": running, "settings": cur, "status": st, "lan_ip": lan,
        "hold": cur["hold_file"].as_str().map(|p| Path::new(p).exists()).unwrap_or(false), "round_trip_kind": if remote { "server" } else { "client" },
        "now": SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0),
        "latency": { "count": rows.len(), "inference_median": q(&inf, 0.5), "round_trip_median": q(&rt, 0.5), "round_trip_p90": q(&rt, 0.9),
                     "server_median": q(&srv, 0.5), "series": series },
        "log": log,
    })
}

/// Stop the server: Ctrl-C to its process group, then SIGTERM if it has not exited in 5 s.
#[tauri::command]
pub async fn serve_stop() -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let Some(mut cur) = serve_current() else { return Ok(json!({ "running": false })) };
        if let Some(pid) = cur["pid"].as_u64() {
            if pid_running(pid) {
                let _ = Command::new("kill").args(["-INT", &format!("-{pid}")]).status();
                for _ in 0..50 {
                    if !pid_running(pid) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                if pid_running(pid) {
                    let _ = Command::new("kill").args(["-TERM", &format!("-{pid}")]).status();
                }
            }
        }
        // A simulated arm started from the app stops with the server.
        if let Some(sp) = fs::read_to_string(serve_dir().join("sim.pid")).ok().and_then(|t| t.trim().parse::<u64>().ok()) {
            if pid_running(sp) {
                let _ = Command::new("kill").args(["-TERM", &format!("-{sp}")]).status();
            }
            let _ = fs::remove_file(serve_dir().join("sim.pid"));
        }
        cur["stopped"] = json!(true);
        fs::write(serve_dir().join("current.json"), serde_json::to_string_pretty(&cur).unwrap()).map_err(|e| e.to_string())?;
        Ok(serve_status())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// A simulated SO-101 (python/geas_vla/serve_sim.py) talking to the running server for `seconds`,
/// with the robot camera names the server maps. For trying the screen without an arm.
#[tauri::command]
pub fn serve_sim(seconds: u32) -> Result<(), String> {
    let s = serve_status();
    if !s["running"].as_bool().unwrap_or(false) {
        return Err("start serving first".into());
    }
    let set = &s["settings"];
    let mut cams: Vec<String> = set["rename"].as_array().cloned().unwrap_or_default().iter()
        .filter_map(|p| p[0].as_str().map(String::from)).filter(|c| safe_name(c)).collect();
    if cams.is_empty() {
        cams = s["status"]["model_cameras"].as_array().cloned().unwrap_or_default().iter().filter_map(|c| c.as_str().map(String::from)).collect();
    }
    let py = workspace().join(".venv-serve/bin/python");
    let log = fs::File::create(serve_dir().join("sim.log")).map_err(|e| e.to_string())?;
    let err = log.try_clone().map_err(|e| e.to_string())?;
    let child = Command::new(py)
        .args(["-m", "geas_vla.serve_sim", "--address", &format!("127.0.0.1:{}", set["port"].as_u64().unwrap_or(8080))])
        .arg("--model").arg(set["model"].as_str().unwrap_or_default())
        .args(["--policy-type", match set["kind"].as_str() { Some("pi0") => "pi0", Some("pi05") => "pi05", _ => "smolvla" }])
        .args(["--cameras", &cams.join(","), "--seconds", &seconds.clamp(5, 600).to_string(), "--fps", &set["fps"].as_u64().unwrap_or(30).to_string()])
        .current_dir(workspace().join("python")).stdin(Stdio::null()).stdout(log).stderr(err).process_group(0)
        .spawn().map_err(|e| e.to_string())?;
    let _ = fs::write(serve_dir().join("sim.pid"), reap(child).to_string());
    Ok(())
}

#[cfg(test)]
mod serve_tests {
    use super::*;

    /// A pi0.5 checkpoint is listed only with a GGUF next to it (models/<name>/gguf), under <name>/base.
    #[test]
    fn lists_pi05_only_with_gguf() {
        let root = std::env::temp_dir().join(format!("geas-pi05-list-{}", std::process::id()));
        let ck = root.join("pi05x/base");
        fs::create_dir_all(&ck).unwrap();
        fs::write(ck.join("config.json"), r#"{"type":"pi05","chunk_size":50,"input_features":{"observation.images.base_0_rgb":{"type":"VISUAL","shape":[3,224,224]},"observation.state":{"type":"STATE","shape":[32]}},"output_features":{"action":{"type":"ACTION","shape":[32]}}}"#).unwrap();
        std::env::set_var("GEAS_MODELS", &root);
        let has = || serve_models().as_array().unwrap().iter().any(|m| m["name"] == "pi05x/base" && m["kind"] == "pi05");
        assert!(!has(), "listed without a GGUF");
        fs::create_dir_all(root.join("pi05x/gguf")).unwrap();
        fs::write(root.join("pi05x/gguf/pi05x-f16.gguf"), b"").unwrap();
        assert!(has(), "not listed with a GGUF");
        assert_eq!(pi05_gguf(&ck).unwrap().file_name().unwrap(), "pi05x-f16.gguf");
        let _ = fs::remove_dir_all(&root);
    }

    /// Real server, real simulated arm, through the app's own commands. Needs the workspace's
    /// .venv-serve and models/smolvla_base: GEAS_WORKSPACE=<workspace> cargo test --release -- --ignored
    #[test]
    #[ignore]
    fn serve_round_trip() {
        let models = serve_models();
        let m = models.as_array().unwrap().iter().find(|m| m["name"].as_str().unwrap_or("").contains("smolvla_base")).expect("smolvla_base");
        assert!(serve_env()["python"].as_bool().unwrap());
        let s = serve_start(m["path"].as_str().unwrap().into(), "float16".into(), 8095, 30, false,
                            vec![("front".into(), "camera1".into()), ("wrist".into(), "camera2".into())],
                            None, Some(1.0), None).expect("start");
        assert!(s["running"].as_bool().unwrap());
        assert!(serve_start(m["path"].as_str().unwrap().into(), "float16".into(), 8096, 30, false, vec![], None, None, None).is_err(),
                "second server refused");
        for _ in 0..60 {
            if serve_status()["status"]["state"].as_str() == Some("ready") { break; }
            std::thread::sleep(Duration::from_millis(500));
        }
        serve_sim(8).expect("sim");
        std::thread::sleep(Duration::from_secs(10));
        let s = serve_status();
        eprintln!("{}", serde_json::to_string_pretty(&json!({"status": s["status"], "latency": s["latency"]})).unwrap());
        assert!(s["status"]["chunks"].as_u64().unwrap_or(0) >= 5, "chunks served");
        assert_eq!(s["status"]["cameras"]["front"].as_str(), Some("camera1"));
        assert!(s["latency"]["inference_median"].as_f64().unwrap() < 400.0);
        assert!(s["latency"]["series"].as_array().unwrap().len() >= 5);
        assert_eq!(s["status"]["limits"]["max_speed"].as_f64(), Some(1.0), "max speed passed to the server");
        // 1 degree per second: any real motion in a chunk is over the limit, so values must be changed.
        assert!(s["status"]["values_limited"].as_u64().unwrap_or(0) > 0, "safety limits applied");
        // Hold: chunks after this repeat the observed position.
        let before = s["status"]["chunks"].as_u64().unwrap_or(0);
        assert!(serve_hold(true).expect("hold")["hold"].as_bool().unwrap());
        serve_sim(5).expect("sim again");
        std::thread::sleep(Duration::from_secs(7));
        let s = serve_status();
        assert!(s["status"]["chunks"].as_u64().unwrap_or(0) > before, "chunks while holding");
        assert_eq!(s["status"]["hold"].as_bool(), Some(true), "last chunk was a hold");
        assert!(!serve_hold(false).expect("release")["hold"].as_bool().unwrap());
        let pid = s["settings"]["pid"].as_u64().unwrap();
        let s = tauri::async_runtime::block_on(serve_stop()).expect("stop");
        assert!(!s["running"].as_bool().unwrap());
        assert_eq!(s["status"]["state"].as_str(), Some("stopped"));
        std::thread::sleep(Duration::from_millis(500));
        assert!(!pid_running(pid), "server process reaped, not a zombie");
    }

    /// A port something else holds on IPv6 only (as Docker does with 8080) is not offered.
    #[test]
    fn port_held_on_ipv6_is_busy() {
        let l = std::net::TcpListener::bind("[::]:0").expect("ipv6 listener");
        let port = l.local_addr().unwrap().port();
        assert!(!port_free(port, false));
        drop(l);
        assert!(port_free(port, false));
    }
}
