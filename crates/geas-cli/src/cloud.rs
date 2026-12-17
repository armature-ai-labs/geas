//! Cloud GPUs for `geas train --cloud jarvislabs`: the user's own JarvisLabs account, through
//! JarvisLabs' official CLI (`jl`, pip package `jarvislabs`).
//!
//! The API token never passes through Geas: `jl` reads it from the JL_API_KEY environment variable
//! or from its own config file (written by `jl setup`, which `geas cloud login` runs). Geas only
//! runs `jl` and reads its JSON output.
//!
//! A cloud run: create one GPU container, upload this workspace (tracked and new files, about
//! 4 MB), and on the box run scripts/cloud_train.sh (Rust toolchain, the pinned microDuck replica,
//! `cargo build`, the PyTorch env, then python/train.py on CUDA with our Rust env on the box's
//! CPU cores). Every 30 s the log comes back into the local run folder, so `geas runs` and the
//! desktop app show progress, and every new checkpoint is copied into it. With --spot, an instance
//! that JarvisLabs takes back is replaced and training resumes from the newest copied checkpoint.
//! At the end, on Ctrl-C, on an error, or after --max-hours, the run
//! folder is downloaded and the instance is destroyed (unless --keep). Billing stops at destroy.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde_json::Value;

/// Remote folders on the box.
const R_WS: &str = "/home/work/geas";
const R_RUN: &str = "/home/work/geas-run";
/// Seconds per training iteration on a 28-vCPU JarvisLabs box (0.80 on an RTX PRO 6000, 13 Dec 2026;
/// about 1.0 on an L4, 17 Dec 2026;
/// HD-1910 walking, 4,096 robots): our Rust env on the CPU cores is most of each iteration.
const SEC_PER_ITER_28CPU: f64 = 0.95;
/// Setup before training starts (toolchain, build, Python env), minutes: about 8 measured on an L4
/// (17 Dec 2026), plus margin.
const SETUP_MIN: f64 = 10.0;

pub struct CloudOpts {
    pub gpu: String,
    pub max_hours: f64,
    pub yes: bool,
    pub keep: bool,
    /// Spot instance: cheaper, can be taken back; Geas then resumes on a new one.
    pub spot: bool,
    pub spot_retries: u32,
    /// Checkpoint (model_N.pt) to continue from.
    pub resume: Option<PathBuf>,
}

fn jl_bin() -> PathBuf {
    if let Some(p) = std::env::var_os("GEAS_JL") {
        return PathBuf::from(p);
    }
    let local = dirs_home().join(".local/bin/jl");
    if local.is_file() {
        local
    } else {
        PathBuf::from("jl")
    }
}

fn dirs_home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default()
}

const INSTALL_HINT: &str = "install JarvisLabs' CLI: uv tool install jarvislabs (or pip install jarvislabs)";
const TOKEN_HINT: &str = "give Geas your JarvisLabs API token one of two ways (it stays with JarvisLabs' CLI, Geas never stores it):\n    geas cloud login               (runs `jl setup`, which asks for the token and saves it in jl's config)\n    export JL_API_KEY=<token>      (for this shell only)\n  Create one at https://jarvislabs.ai/settings/api-keys";

/// Run `jl <args> --json`, return the parsed JSON (stdout). Errors carry jl's own message.
fn jl_json(args: &[&str]) -> Result<Value> {
    let out = Command::new(jl_bin())
        .args(args)
        .arg("--json")
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("could not run jl; {INSTALL_HINT}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let v: Option<Value> = serde_json::from_str(stdout.trim()).ok();
    if !out.status.success() {
        let msg = v
            .as_ref()
            .and_then(|v| v.get("error").or_else(|| v.get("message")).and_then(|x| x.as_str()).map(String::from))
            .unwrap_or_else(|| format!("{}{}", stdout.trim(), String::from_utf8_lossy(&out.stderr).trim()));
        let low = msg.to_lowercase();
        if low.contains("token") || low.contains("unauthor") || low.contains("401") || low.contains("api key") {
            bail!("JarvisLabs did not accept the API token ({msg})\n  {TOKEN_HINT}");
        }
        bail!("jl {} failed: {msg}", args.join(" "));
    }
    v.with_context(|| format!("jl {} did not return JSON", args.join(" ")))
}

/// Run `jl exec <id> -- bash -lc <script>`; returns (exit code, stdout).
fn jl_exec(id: i64, script: &str) -> Result<(i64, String)> {
    let out = Command::new(jl_bin())
        .args(["exec", &id.to_string(), "--json", "--", "bash", "-lc", script])
        .stdin(Stdio::null())
        .output()
        .context("could not run jl exec")?;
    let v: Value = serde_json::from_str(String::from_utf8_lossy(&out.stdout).trim())
        .with_context(|| format!("jl exec: no JSON ({})", String::from_utf8_lossy(&out.stderr).trim()))?;
    Ok((
        v["exit_code"].as_i64().unwrap_or(-1),
        v["stdout"].as_str().unwrap_or("").to_string(),
    ))
}

fn jl_plain(args: &[&str]) -> Result<bool> {
    Ok(Command::new(jl_bin())
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .status()
        .context("could not run jl")?
        .success())
}

fn account() -> Result<(f64, String, i64)> {
    let s = jl_json(&["status"])?;
    let bal = s["balance"]["balance"].as_f64().unwrap_or(0.0);
    let cur = s["currency"].as_str().unwrap_or("INR").to_string();
    let running = s["resources"]["running_instances"].as_i64().unwrap_or(0)
        + s["resources"]["running_vms"].as_i64().unwrap_or(0);
    Ok((bal, cur, running))
}

fn money(cur: &str, x: f64) -> String {
    if cur == "INR" {
        format!("Rs {x:.0}")
    } else {
        format!("{x:.2} {cur}")
    }
}

#[derive(Clone, Debug)]
struct GpuOffer {
    gpu: String,
    region: String,
    free: i64,
    price: f64,
    spot: f64,
    cpus: i64,
    vram: String,
}

fn offers() -> Result<Vec<GpuOffer>> {
    let v = jl_json(&["gpus"])?;
    let mut o: Vec<GpuOffer> = v
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter(|g| g["workload_type"].as_str().unwrap_or("container") == "container")
        .map(|g| GpuOffer {
            gpu: g["gpu_type"].as_str().unwrap_or("?").to_string(),
            region: g["region"].as_str().unwrap_or("").to_string(),
            free: g["effective_num_free_devices"].as_i64().or(g["num_free_devices"].as_i64()).unwrap_or(0),
            price: g["price_per_hour"].as_f64().unwrap_or(0.0),
            spot: g["spot_price"].as_f64().unwrap_or(0.0),
            cpus: g["cpus_per_gpu"].as_i64().unwrap_or(0),
            vram: g["vram"].as_str().map(String::from).unwrap_or_else(|| g["vram"].to_string()),
        })
        .collect();
    o.sort_by(|a, b| a.price.partial_cmp(&b.price).unwrap());
    Ok(o)
}

/// Minutes for `iters` iterations at `envs` robots on a box with `cpus` vCPUs (physics on the CPUs).
fn est_minutes(iters: u32, envs: u32, cpus: i64) -> f64 {
    let per = SEC_PER_ITER_28CPU * (28.0 / cpus.max(4) as f64) * (envs as f64 / 4096.0);
    SETUP_MIN + iters as f64 * per / 60.0
}

// ---------- geas cloud ----------

pub fn login() -> Result<u8> {
    println!("Starting JarvisLabs' own setup. Paste your API token when it asks; it is saved in jl's config, not by Geas.");
    let st = Command::new(jl_bin())
        .arg("setup")
        .status()
        .with_context(|| format!("could not run jl; {INSTALL_HINT}"))?;
    Ok(if st.success() { 0 } else { 1 })
}

/// The Python that runs jl (from its #! line), for using JarvisLabs' own library directly.
fn jl_python() -> Option<PathBuf> {
    let text = fs::read_to_string(jl_bin()).ok()?;
    let first = text.lines().next()?;
    let p = PathBuf::from(first.strip_prefix("#!")?.trim());
    p.is_file().then_some(p)
}

/// Read a token from stdin, check it with JarvisLabs, and save it in jl's config (owner-only file),
/// as `jl setup` does but without installing its agent skill files. For the desktop app.
pub fn login_stdin() -> Result<u8> {
    let py = jl_python().with_context(|| format!("JarvisLabs' CLI not found; {INSTALL_HINT}"))?;
    let script = r#"
import sys
from jarvislabs.client import Client
from jarvislabs.config import load_config, save_config
tok = sys.stdin.readline().strip()
if not tok:
    print("no token given"); sys.exit(2)
try:
    Client(api_key=tok).account.user_info()
except Exception as e:
    print("JarvisLabs did not accept this token: %s" % e); sys.exit(1)
c = load_config(); c.setdefault("auth", {})["token"] = tok; save_config(c)
print("signed in")
"#;
    let mut child = Command::new(py)
        .args(["-c", script])
        .stdin(Stdio::piped())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()?;
    let mut tok = String::new();
    std::io::stdin().read_line(&mut tok)?;
    child.stdin.as_mut().unwrap().write_all(tok.as_bytes())?;
    drop(child.stdin.take());
    Ok(if child.wait()?.success() { 0 } else { 1 })
}

pub fn status_json() -> Result<u8> {
    let v = match account() {
        Ok((bal, cur, running)) => {
            let inst: Vec<Value> = geas_instances()
                .unwrap_or_default()
                .into_iter()
                .map(|(id, name, st)| serde_json::json!({"id": id, "name": name, "status": st}))
                .collect();
            serde_json::json!({"installed": true, "signed_in": true, "balance": bal, "currency": cur,
                               "running": running, "geas_instances": inst})
        }
        Err(e) => {
            let msg = format!("{e:#}");
            let installed = !msg.contains("could not run jl");
            serde_json::json!({"installed": installed, "signed_in": false,
                               "error": msg.lines().next().unwrap_or("").to_string()})
        }
    };
    println!("{v}");
    Ok(0)
}

pub fn gpus_json(iters: u32, envs: u32) -> Result<u8> {
    let (_, cur, _) = account()?;
    let v: Vec<Value> = offers()?
        .into_iter()
        .map(|o| {
            let min = est_minutes(iters, envs, o.cpus);
            serde_json::json!({"gpu": o.gpu, "region": o.region, "free": o.free, "vcpus": o.cpus, "vram": o.vram,
                               "price_per_hour": o.price, "spot_price_per_hour": o.spot, "currency": cur, "minutes": min,
                               "cost": o.price * min / 60.0, "spot_cost": o.spot * min / 60.0})
        })
        .collect();
    println!("{}", Value::Array(v));
    Ok(0)
}

pub fn status() -> Result<u8> {
    let (bal, cur, running) = account()?;
    println!("JarvisLabs: signed in, balance {}, running instances {running}", money(&cur, bal));
    let mine = geas_instances()?;
    for (id, name, st) in &mine {
        println!("  Geas instance {id} {name} ({st})");
    }
    Ok(0)
}

pub fn gpus(iters: u32, envs: u32) -> Result<u8> {
    let (bal, cur, _) = account()?;
    println!(
        "JarvisLabs GPU containers (balance {}). Estimate for {iters} iterations at {envs} robots:",
        money(&cur, bal)
    );
    println!("{:<14} {:<6} {:>5} {:>6} {:>6} {:>10} {:>10} {:>8} {:>10} {:>10}", "GPU", "region", "free", "vCPU", "VRAM", "per hour", "spot/h", "minutes", "est. cost", "spot cost");
    for o in offers()? {
        let min = est_minutes(iters, envs, o.cpus);
        println!(
            "{:<14} {:<6} {:>5} {:>6} {:>6} {:>10} {:>10} {:>8.0} {:>10} {:>10}",
            o.gpu,
            o.region,
            o.free,
            o.cpus,
            o.vram,
            money(&cur, o.price),
            money(&cur, o.spot),
            min,
            money(&cur, o.price * min / 60.0),
            money(&cur, o.spot * min / 60.0)
        );
    }
    println!("Training speed follows vCPUs (physics runs on the CPU cores); the learner needs little GPU. L4 (28 vCPU) is usually the best value; --spot is cheaper and resumes automatically if the instance is taken back.");
    Ok(0)
}

/// (id, name, status) of instances whose name starts with "geas-".
fn geas_instances() -> Result<Vec<(i64, String, String)>> {
    let v = jl_json(&["list"])?;
    Ok(v.as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter_map(|i| {
            let name = i["name"].as_str()?.to_string();
            name.starts_with("geas-").then(|| {
                (
                    i["machine_id"].as_i64().unwrap_or(-1),
                    name,
                    i["status"].as_str().unwrap_or("").to_string(),
                )
            })
        })
        .collect())
}

pub fn destroy(id: i64) -> Result<u8> {
    Ok(if jl_plain(&["destroy", &id.to_string(), "--yes"])? { 0 } else { 1 })
}

// ---------- geas train --cloud jarvislabs ----------

fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

/// Tracked and new (not ignored) files of the workspace, as a .tgz in `dir`.
fn bundle(root: &Path, dir: &Path) -> Result<PathBuf> {
    let list = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["ls-files", "-co", "--exclude-standard", "-z"])
        .output()
        .context("git ls-files (the workspace must be a git checkout)")?;
    if !list.status.success() {
        bail!("git ls-files failed in {}", root.display());
    }
    let tgz = dir.join("geas-workspace.tgz");
    let mut tar = Command::new("tar")
        .arg("-czf")
        .arg(&tgz)
        .args(["--null", "-T", "-"])
        .current_dir(root)
        .stdin(Stdio::piped())
        .spawn()
        .context("tar")?;
    tar.stdin.as_mut().unwrap().write_all(&list.stdout)?;
    if !tar.wait()?.success() {
        bail!("packing the workspace failed");
    }
    Ok(tgz)
}

fn confirm(q: &str) -> Result<bool> {
    print!("{q} [y/N] ");
    std::io::stdout().flush()?;
    let mut s = String::new();
    std::io::stdin().read_line(&mut s)?;
    Ok(matches!(s.trim(), "y" | "Y" | "yes" | "Yes"))
}

fn last_progress(log: &str) -> Option<String> {
    let mut it = None;
    let mut rew = None;
    for l in log.lines() {
        let t = l.trim();
        if t.starts_with("Learning iteration") {
            it = Some(t.trim_start_matches("Learning iteration").trim().to_string());
        } else if t.starts_with("Mean reward:") {
            rew = Some(t.trim_start_matches("Mean reward:").trim().to_string());
        } else if t.starts_with("== geas cloud:") {
            it = Some(t.trim_start_matches("== geas cloud:").trim().to_string());
            rew = None;
        }
    }
    it.map(|i| match rew {
        Some(r) => format!("iteration {i}, reward {r}"),
        None => i,
    })
}

/// Iteration number of a checkpoint named model_N.pt.
fn ckpt_iter(p: &Path) -> Option<u32> {
    p.file_name()?.to_str()?.strip_prefix("model_")?.strip_suffix(".pt")?.parse().ok()
}

/// Newest model_N.pt in the local run folder.
fn latest_local_ckpt(out: &Path) -> Option<(u32, PathBuf)> {
    fs::read_dir(out)
        .ok()?
        .flatten()
        .filter_map(|e| ckpt_iter(&e.path()).map(|n| (n, e.path())))
        .max_by_key(|x| x.0)
}

fn set_arg(args: &mut Vec<String>, flag: &str, value: String) {
    if let Some(i) = args.iter().position(|a| a == flag) {
        if i + 1 < args.len() {
            args[i + 1] = value;
            return;
        }
    }
    args.push(flag.into());
    args.push(value);
}

/// Status of the Geas instance with this name, if it exists.
fn instance_by_name(name: &str) -> Option<(i64, String)> {
    geas_instances().ok()?.into_iter().find(|x| x.1 == name).map(|(id, _, st)| (id, st))
}

enum Outcome {
    Done,
    Failed,
    Stopped,
    /// The instance went away (spot instance taken back, or unreachable for minutes).
    Lost,
}

struct Attempt<'a> {
    offer: &'a GpuOffer,
    o: &'a CloudOpts,
    out: &'a Path,
    tmp: &'a Path,
    tgz: &'a Path,
    stop: &'a AtomicBool,
    started: Instant,
    price: f64,
    cur: &'a str,
}

/// Copy checkpoints the box has finished writing (older than 15 s) that the run folder lacks.
fn sync_checkpoints(id: i64, out: &Path) -> usize {
    let cmd = format!(
        "cd {R_RUN} 2>/dev/null && find . -maxdepth 1 -name 'model_*.pt' ! -newermt \"$(date -d '-15 sec' '+%F %T')\" -printf '%f\\n'"
    );
    let Ok((0, so)) = jl_exec(id, &cmd) else { return 0 };
    let mut n = 0;
    for f in so.lines().map(str::trim).filter(|f| f.starts_with("model_") && f.ends_with(".pt")) {
        let dst = out.join(f);
        if dst.is_file() {
            continue;
        }
        let part = out.join(format!(".{f}.part"));
        if jl_json(&["download", &id.to_string(), &format!("{R_RUN}/{f}"), part.to_str().unwrap()]).is_ok()
            && fs::rename(&part, &dst).is_ok()
        {
            n += 1;
        } else {
            let _ = fs::remove_file(&part);
        }
    }
    n
}

impl Attempt<'_> {
    /// One instance: create, upload, train, sync, download, destroy. Returns the outcome and the
    /// minutes the instance existed.
    fn run(&self, name: &str, args: &[String], resume: Option<&Path>, record: &dyn Fn(i64, &str, f64)) -> Result<(Outcome, f64)> {
        let o = self.o;
        let gpu = &self.offer.gpu;
        println!("geas: creating {}{gpu} instance {name} (a few minutes)", if o.spot { "spot " } else { "" });
        let mut create = vec!["create", "--gpu", gpu.as_str(), "--name", name, "--storage", "50", "--yes"];
        if o.spot {
            create.push("--spot");
        }
        let t0 = Instant::now();
        let inst = match jl_json(&create) {
            Ok(v) => v,
            Err(e) => {
                // Stopped or failed while creating: an instance may exist anyway; find it by name.
                if let Some((iid, _)) = instance_by_name(name) {
                    let ok = jl_plain(&["destroy", &iid.to_string(), "--yes"]).unwrap_or(false);
                    eprintln!("geas: instance {iid} ({name}) {}", if ok { "destroyed" } else { "COULD NOT BE DESTROYED: run jl destroy" });
                }
                return Err(e.context("creating the JarvisLabs instance"));
            }
        };
        let mut id = inst["machine_id"].as_i64().context("jl create: no machine_id")?;
        let mins = |t0: Instant| t0.elapsed().as_secs_f64() / 60.0;
        record(id, "created", mins(t0));
        println!("geas: instance {id} is running (if this program is killed: jl destroy {id})");

        let outcome = (|| -> Result<Outcome> {
            println!("geas: uploading the workspace{}", if resume.is_some() { " and the checkpoint to resume from" } else { "" });
            jl_json(&["upload", &id.to_string(), self.tgz.to_str().unwrap(), "/home/work/geas-workspace.tgz"])
                .context("upload failed")?;
            if let Some(r) = resume {
                jl_json(&["upload", &id.to_string(), r.to_str().unwrap(), "/home/work/geas-resume.pt"])
                    .context("uploading the checkpoint failed")?;
            }
            let qargs: Vec<String> = args.iter().map(|a| sh_quote(a)).collect();
            let launch = format!(
                "mkdir -p {R_WS} {R_RUN} && tar -xzf /home/work/geas-workspace.tgz -C {R_WS} && cd {R_WS} && \
                 (nohup bash scripts/cloud_train.sh {R_RUN} -- {} > {R_RUN}/train.log 2>&1 < /dev/null &) && echo started",
                qargs.join(" ")
            );
            let (code, so) = jl_exec(id, &launch)?;
            if code != 0 || !so.contains("started") {
                bail!("could not start training on the box (exit {code}): {so}");
            }
            record(id, "training", mins(t0));
            let mut last_dl = Instant::now() - Duration::from_secs(3600);
            let mut misses = 0;
            loop {
                for _ in 0..30 {
                    if self.stop.load(Ordering::SeqCst) {
                        return Ok(Outcome::Stopped);
                    }
                    std::thread::sleep(Duration::from_secs(1));
                }
                if self.started.elapsed().as_secs_f64() > o.max_hours * 3600.0 {
                    eprintln!("geas: --max-hours {} reached, stopping", o.max_hours);
                    return Ok(Outcome::Stopped);
                }
                let (code, so) = jl_exec(id, &format!("cat {R_RUN}/STATUS 2>/dev/null; echo ===; tail -c 4000 {R_RUN}/train.log"))
                    .unwrap_or((-1, String::new()));
                if code != 0 {
                    misses += 1;
                    match instance_by_name(name) {
                        None => {
                            eprintln!("geas: instance {id} is gone");
                            return Ok(Outcome::Lost);
                        }
                        Some((nid, st)) if !st.to_lowercase().contains("running") => {
                            eprintln!("geas: instance {nid} is {st}");
                            id = nid;
                            return Ok(Outcome::Lost);
                        }
                        Some((nid, _)) => id = nid,
                    }
                    if misses >= 6 {
                        eprintln!("geas: instance {id} has not answered for 3 minutes");
                        return Ok(Outcome::Lost);
                    }
                    eprintln!("geas: could not reach the instance, retrying");
                    continue;
                }
                misses = 0;
                let (st, log) = so.split_once("===").unwrap_or(("", &so));
                if let Some(p) = last_progress(log) {
                    println!("geas: [{:.0} min] {p}", self.started.elapsed().as_secs_f64() / 60.0);
                }
                if last_dl.elapsed() > Duration::from_secs(60) {
                    let _ = jl_json(&["download", &id.to_string(), &format!("{R_RUN}/train.log"), self.out.join("train.log").to_str().unwrap()]);
                    let n = sync_checkpoints(id, self.out);
                    if n > 0 {
                        if let Some((it, _)) = latest_local_ckpt(self.out) {
                            println!("geas: checkpoint model_{it}.pt saved locally");
                        }
                    }
                    last_dl = Instant::now();
                }
                let st = st.trim();
                if st.starts_with("done") {
                    return Ok(Outcome::Done);
                }
                if st.starts_with("failed") {
                    eprintln!("geas: training failed on the box ({st}); the log is in {}", self.out.join("train.log").display());
                    return Ok(Outcome::Failed);
                }
            }
        })();

        // Bring back what exists (a lost instance usually has nothing to give), then stop billing.
        let lost = matches!(outcome, Ok(Outcome::Lost));
        if !lost {
            println!("geas: downloading the run folder");
            let dl = self.tmp.join(format!("run-{id}"));
            match jl_json(&["download", &id.to_string(), R_RUN, dl.to_str().unwrap(), "--recursive"]) {
                Ok(_) => {
                    let src = if dl.join("geas-run").is_dir() { dl.join("geas-run") } else { dl.clone() };
                    if let Ok(rd) = fs::read_dir(&src) {
                        for e in rd.flatten() {
                            let _ = fs::rename(e.path(), self.out.join(e.file_name()));
                        }
                    }
                }
                Err(e) => eprintln!("geas: download failed: {e:#}"),
            }
        }
        let keep = o.keep && !lost;
        if keep {
            record(id, "kept", mins(t0));
            println!("geas: --keep: instance {id} is still running and billing; destroy it with: geas cloud destroy {id}");
        } else {
            // The id can change if the instance was paused and resumed: look it up by name.
            if let Some((nid, _)) = instance_by_name(name) {
                id = nid;
            } else if lost {
                record(id, "gone", mins(t0));
                return outcome.map(|x| (x, mins(t0)));
            }
            if jl_plain(&["destroy", &id.to_string(), "--yes"]).unwrap_or(false) {
                record(id, "destroyed", mins(t0));
                println!(
                    "geas: instance {id} destroyed after {:.0} min (about {}); billing stopped",
                    mins(t0),
                    money(self.cur, self.price * mins(t0) / 60.0)
                );
            } else {
                record(id, "destroy failed", mins(t0));
                eprintln!("geas: COULD NOT DESTROY instance {id}; it is still billing. Run: jl destroy {id}");
            }
        }
        outcome.map(|x| (x, mins(t0)))
    }
}

/// Train on a JarvisLabs GPU. `train_args` are python/train.py's arguments (without --log-dir,
/// --device and --resume); `out` is the local run folder, which already holds geas.toml. With
/// `o.spot`, a spot instance that is taken back is replaced (up to `o.spot_retries` times) and
/// training resumes from the newest checkpoint already copied to `out`.
pub fn train_jarvislabs(
    root: &Path,
    out: &Path,
    train_args: &[String],
    iters: u32,
    envs: u32,
    o: &CloudOpts,
) -> Result<u8> {
    let (bal, cur, _) = account()?;
    let offer = offers()?
        .into_iter()
        .filter(|x| x.gpu.eq_ignore_ascii_case(&o.gpu))
        .max_by_key(|x| x.free)
        .with_context(|| format!("JarvisLabs has no '{}' containers; see `geas cloud gpus`", o.gpu))?;
    if offer.free <= 0 {
        bail!("no free {} right now on JarvisLabs; pick another with --gpu (see `geas cloud gpus`)", offer.gpu);
    }
    let price = if o.spot && offer.spot > 0.0 { offer.spot } else { offer.price };
    let start_iter = o.resume.as_deref().and_then(ckpt_iter).unwrap_or(0);
    let target = start_iter + iters;
    let min = est_minutes(iters, envs, offer.cpus);
    let est = price * min / 60.0;
    let cap = price * o.max_hours;
    println!(
        "geas: JarvisLabs {}{} ({} vCPU, {} GB) at {}/h. This run: about {:.0} min, about {} (stops at {:.1} h, at most {}). Balance {}.",
        if o.spot { "spot " } else { "" },
        offer.gpu,
        offer.cpus,
        offer.vram,
        money(&cur, price),
        min,
        money(&cur, est),
        o.max_hours,
        money(&cur, cap),
        money(&cur, bal)
    );
    if o.spot {
        println!("geas: spot instances can be taken back by JarvisLabs; Geas then resumes on a new one (up to {} times) from the last checkpoint", o.spot_retries);
    }
    if bal < est * 1.2 {
        bail!("balance {} is below this run's estimate; top up at jarvislabs.ai first", money(&cur, bal));
    }
    if !o.yes && !confirm(&format!("Create a {}{} instance on your JarvisLabs account and start billing?", if o.spot { "spot " } else { "" }, offer.gpu))? {
        println!("geas: nothing created");
        return Ok(1);
    }

    let stop = Arc::new(AtomicBool::new(false));
    {
        let s = stop.clone();
        let _ = ctrlc::set_handler(move || {
            if s.swap(true, Ordering::SeqCst) {
                eprintln!("\ngeas: already stopping (downloading the run, then destroying the instance)");
            } else {
                eprintln!("\ngeas: stopping: downloading the run, then destroying the instance");
            }
        });
    }

    let tmp = std::env::temp_dir().join(format!("geas-cloud-{}", std::process::id()));
    fs::create_dir_all(&tmp)?;
    let tgz = bundle(root, &tmp)?;
    let stem = out.file_name().and_then(|s| s.to_str()).unwrap_or("run");
    let started = Instant::now();
    let at = Attempt { offer: &offer, o, out, tmp: &tmp, tgz: &tgz, stop: &stop, started, price, cur: &cur };

    // cloud.json: one entry per instance, plus totals.
    let history = std::cell::RefCell::new(Vec::<Value>::new());
    let write_record = |state: &str| {
        let h = history.borrow();
        let minutes: f64 = h.iter().map(|x| x["minutes"].as_f64().unwrap_or(0.0)).sum();
        let last = h.last().cloned().unwrap_or(Value::Null);
        let v = serde_json::json!({
            "provider": "jarvislabs", "gpu": offer.gpu, "region": offer.region, "vcpus": offer.cpus,
            "spot": o.spot, "price_per_hour": price, "currency": cur,
            "instance_id": last["instance_id"], "instance_name": last["instance_name"],
            "state": state, "minutes": minutes, "est_cost": price * minutes / 60.0,
            "target_iterations": target, "instances": *h,
        });
        let _ = fs::write(out.join("cloud.json"), serde_json::to_string_pretty(&v).unwrap());
    };

    let mut resume = o.resume.clone();
    let mut attempt = 0u32;
    let mut final_outcome = Outcome::Failed;
    let mut err: Option<anyhow::Error> = None;
    loop {
        attempt += 1;
        let from = resume.as_deref().and_then(ckpt_iter).unwrap_or(0);
        let remaining = target.saturating_sub(from);
        if remaining == 0 {
            final_outcome = Outcome::Done;
            break;
        }
        let mut args = train_args.to_vec();
        set_arg(&mut args, "--iters", remaining.to_string());
        if resume.is_some() {
            set_arg(&mut args, "--resume", "/home/work/geas-resume.pt".into());
            println!("geas: resuming from iteration {from}, {remaining} to go");
        }
        // JarvisLabs allows at most 40 characters.
        let base: String = format!("geas-{stem}").chars().take(36).collect();
        let name = if attempt == 1 { format!("geas-{stem}").chars().take(40).collect() } else { format!("{base}-r{attempt}") };
        history.borrow_mut().push(serde_json::json!({"instance_name": name, "from_iteration": from, "minutes": 0.0}));
        let rec = |id: i64, state: &str, m: f64| {
            if let Some(last) = history.borrow_mut().last_mut() {
                last["instance_id"] = id.into();
                last["state"] = state.into();
                last["minutes"] = m.into();
            }
            write_record(state);
        };
        match at.run(&name, &args, resume.as_deref(), &rec) {
            Ok((Outcome::Lost, _)) if o.spot && attempt <= o.spot_retries && !stop.load(Ordering::SeqCst) => {
                let log = out.join("train.log");
                if log.is_file() {
                    let _ = fs::rename(&log, out.join(format!("train.instance{attempt}.log")));
                }
                resume = latest_local_ckpt(out).map(|x| x.1).or(resume);
                println!(
                    "geas: the spot instance was taken back; starting another ({} of {})",
                    attempt, o.spot_retries
                );
                continue;
            }
            Ok((oc, _)) => {
                final_outcome = oc;
                break;
            }
            Err(e) => {
                err = Some(e);
                break;
            }
        }
    }
    let _ = fs::remove_dir_all(&tmp);
    let total: f64 = history.borrow().iter().map(|x| x["minutes"].as_f64().unwrap_or(0.0)).sum();
    let state = match (&final_outcome, &err) {
        (_, Some(_)) => "error",
        (Outcome::Done, _) => "finished",
        (Outcome::Stopped, _) => "stopped",
        (Outcome::Lost, _) => "lost",
        (Outcome::Failed, _) => "failed",
    };
    write_record(state);
    if attempt > 1 || o.spot {
        println!("geas: {} instance(s), {:.0} min in all, about {}", attempt, total, money(&cur, price * total / 60.0));
    }
    if let Some(e) = err {
        return Err(e);
    }
    match final_outcome {
        Outcome::Done => {
            println!("geas: run finished: {}", out.display());
            Ok(0)
        }
        Outcome::Lost => {
            eprintln!(
                "geas: the instance was lost and no retries are left; resume with: geas train --resume {} --cloud jarvislabs",
                latest_local_ckpt(out).map(|x| x.1.display().to_string()).unwrap_or_else(|| "<checkpoint>".into())
            );
            Ok(1)
        }
        _ => Ok(1),
    }
}
