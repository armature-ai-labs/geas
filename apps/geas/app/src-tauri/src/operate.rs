// SPDX-License-Identifier: Apache-2.0
//! The Operate screen (ui/operate.js): talk to a simulated duck. This runs `geas operate --json` from the workspace
//! and carries messages between it and the page. API keys go from the system keychain to that program and never to
//! the page; an address the page gives is used only for a model without a key.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};

use serde_json::{json, Value};
use tauri::{AppHandle, Emitter};

const PROVIDERS: [(&str, &str); 4] = [("anthropic", "Anthropic"), ("openai", "OpenAI"), ("google", "Google Gemini"), ("openrouter", "OpenRouter")];
/// Events kept for a page that opens later.
const KEPT: usize = 600;

/// What the program has told so far.
#[derive(Default)]
struct Seen {
    look: Value,
    hello: Value,
    memory: Value,
    plan: Value,
    plans: Value,
    duck: Value,
    events: Vec<Value>,
    /// Its last words on stderr.
    errors: Vec<String>,
    ended: bool,
}

struct Running {
    stdin: ChildStdin,
    policy: Option<String>,
    seen: Arc<Mutex<Seen>>,
}

#[derive(Default)]
pub struct Operate(Mutex<Option<Running>>);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Seen {
    /// Keep what a page needs to catch up. Whether the event should go to an open page too.
    fn take(&mut self, v: &Value) -> bool {
        match v["ev"].as_str().unwrap_or("") {
            "look" => {
                self.look = v["look"].clone();
                return false; // a megabyte: the page asks for it
            }
            "hello" => self.hello = v.clone(),
            "memory" => self.memory = v["memory"].clone(),
            "plan" => self.plan = v["plan"].clone(),
            "plans" => self.plans = v.clone(),
            "duck" => self.duck = v.clone(),
            "models" | "local" | "plan_refused" => {}
            "new_talk" => self.events.clear(),
            _ => {
                self.events.push(v.clone());
                if self.events.len() > KEPT {
                    self.events.remove(0);
                }
            }
        }
        true
    }
}

fn start(app: &AppHandle, geas: &Path, workspace: &Path, policy: Option<String>) -> Result<Running, String> {
    let mut cmd = Command::new(geas);
    cmd.arg("--root").arg(workspace).args(["operate", "--json"]);
    if let Some(p) = &policy {
        cmd.arg("--policy").arg(p);
    }
    let mut child = cmd
        .current_dir(workspace)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not run geas: {e}"))?;
    let seen = Arc::new(Mutex::new(Seen::default()));
    let (stdin, stdout, stderr) = (child.stdin.take().unwrap(), child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let s = seen.clone();
    let errors = std::thread::spawn(move || {
        for l in BufReader::new(stderr).lines().map_while(Result::ok) {
            let mut s = lock(&s);
            s.errors.push(l);
            if s.errors.len() > 8 {
                s.errors.remove(0);
            }
        }
    });
    let (s, app) = (seen.clone(), app.clone());
    std::thread::spawn(move || {
        for l in BufReader::new(stdout).lines().map_while(Result::ok) {
            let Ok(v) = serde_json::from_str::<Value>(&l) else { continue };
            if lock(&s).take(&v) {
                let _ = app.emit_to("main", "operate", v);
            }
        }
        let _ = child.wait();
        let _ = errors.join();
        let errors = {
            let mut s = lock(&s);
            s.ended = true;
            s.errors.clone()
        };
        let _ = app.emit_to("main", "operate", json!({ "ev": "ended", "errors": errors }));
    });
    Ok(Running { stdin, policy, seen })
}

fn write(r: &mut Running, m: &Value) -> Result<(), String> {
    writeln!(r.stdin, "{m}").and_then(|_| r.stdin.flush()).map_err(|_| "the simulated duck is not running: open this screen again".into())
}

/// A checkpoint the page may name: an .npz in the workspace's run folders.
fn policy_path(runs: &Path, p: &str) -> Result<PathBuf, String> {
    let p = Path::new(p).canonicalize().map_err(|_| format!("{p} not found"))?;
    let runs = runs.canonicalize().map_err(|e| e.to_string())?;
    if p.starts_with(runs) && p.extension().is_some_and(|x| x == "npz") {
        Ok(p)
    } else {
        Err("the policy must be a checkpoint from this workspace's runs".into())
    }
}

/// Start the simulated duck if it is not there yet (or walks with another policy), and say all that happened so far.
#[tauri::command(async)]
pub fn operate_open(app: AppHandle, operate: tauri::State<Operate>, policy: Option<String>) -> Result<Value, String> {
    let (geas, workspace) = (crate::geas::geas_bin(), crate::geas::workspace());
    if !geas.exists() {
        return Err("geas is not built in this workspace".into());
    }
    let policy = policy.filter(|p| !p.is_empty()).map(|p| policy_path(&workspace.join("runs"), &p)).transpose()?.map(|p| p.to_string_lossy().to_string());
    let mut g = lock(&operate.0);
    if g.as_ref().is_none_or(|r| r.policy != policy || lock(&r.seen).ended) {
        *g = None; // closes its stdin: it stops the duck and ends
        *g = Some(start(&app, &geas, &workspace, policy)?);
    }
    let s = lock(&g.as_ref().unwrap().seen);
    Ok(json!({
        "look": s.look, "hello": s.hello, "memory": s.memory, "plan": s.plan, "plans": s.plans, "duck": s.duck, "events": s.events, "ended": s.ended, "errors": s.errors,
        "providers": PROVIDERS.map(|(id, label)| json!({ "id": id, "label": label, "has_key": crate::models::key(id).is_some() })),
    }))
}

/// Put in what only this side knows. The page's own address and key count for nothing with a cloud service.
fn with_key(m: &Value, key: impl Fn(&str) -> Option<String>) -> Result<Value, String> {
    let provider = m["provider"].as_str().unwrap_or("");
    let model = &m["model"];
    if provider == "local" {
        return Ok(json!({ "provider": provider, "model": model, "url": m["url"] }));
    }
    if !PROVIDERS.iter().any(|p| p.0 == provider) {
        return Err("unknown provider".into());
    }
    let key = key(provider).ok_or_else(|| format!("there is no API key for {provider} on this computer"))?;
    Ok(json!({ "provider": provider, "model": model, "key": key }))
}

/// Pass a message from the page on to the duck's program.
#[tauri::command(async)]
pub fn operate_send(operate: tauri::State<Operate>, message: Value) -> Result<(), String> {
    let mut m = message;
    if let Some(list) = m["models"].as_array() {
        // The first one must work. One that is only there in case is left out if it cannot.
        let all: Vec<Result<Value, String>> = list.iter().map(|x| with_key(x, crate::models::key)).collect();
        if let Some(Err(e)) = all.first() {
            return Err(e.clone());
        }
        m["models"] = all.into_iter().flatten().collect();
    }
    if m["do"] == "models" {
        m = with_key(&m, crate::models::key)?;
        m["do"] = json!("models");
    }
    match lock(&operate.0).as_mut() {
        Some(r) => write(r, &m),
        None => Err("the simulated duck is not running: open this screen again".into()),
    }
}

impl Operate {
    /// Stop all stops the simulated duck too.
    pub fn stop(&self) {
        if let Some(r) = lock(&self.0).as_mut() {
            let _ = write(r, &json!({ "do": "emergency_stop" }));
        }
    }
    pub fn close(&self) {
        *lock(&self.0) = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_never_goes_to_an_address_the_page_gives() {
        let key = |p: &str| (p == "openai").then(|| "secret".to_string());
        let m = with_key(&json!({ "provider": "openai", "model": "x", "url": "http://evil.example", "key": "mine" }), key).unwrap();
        assert_eq!(m, json!({ "provider": "openai", "model": "x", "key": "secret" }));
        let m = with_key(&json!({ "provider": "local", "model": "x", "url": "http://127.0.0.1:11434/v1", "key": "k" }), key).unwrap();
        assert!(m.get("key").is_none() && m["url"] == "http://127.0.0.1:11434/v1");
        assert!(with_key(&json!({ "provider": "google", "model": "x" }), key).is_err());
        assert!(with_key(&json!({ "provider": "other", "model": "x" }), |_| Some("s".into())).is_err());
    }

    #[test]
    fn a_page_that_opens_later_gets_the_conversation_but_not_an_old_one() {
        let mut s = Seen::default();
        assert!(!s.take(&json!({ "ev": "look", "look": { "meshes": [] } })));
        assert!(s.take(&json!({ "ev": "say", "text": "old" })) && s.take(&json!({ "ev": "new_talk" })));
        for n in 0..KEPT + 5 {
            s.take(&json!({ "ev": "say", "text": n }));
        }
        assert_eq!((s.events.len(), &s.events[0]["text"]), (KEPT, &json!(5)));
    }

    #[test]
    fn only_checkpoints_from_the_runs_folder() {
        let d = std::env::temp_dir().join(format!("geas-operate-path-{}", std::process::id()));
        std::fs::create_dir_all(d.join("runs/a")).unwrap();
        for f in ["runs/a/model_1.npz", "runs/a/x.txt", "other.npz"] {
            std::fs::write(d.join(f), "").unwrap();
        }
        let ok = |f: &str| policy_path(&d.join("runs"), &d.join(f).to_string_lossy()).is_ok();
        assert!(ok("runs/a/model_1.npz") && !ok("runs/a/x.txt") && !ok("other.npz") && !ok("runs/../other.npz"));
        std::fs::remove_dir_all(d).unwrap();
    }
}
