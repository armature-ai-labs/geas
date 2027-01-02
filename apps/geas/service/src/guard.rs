// SPDX-License-Identifier: Apache-2.0
//! The guard on the duck: `duck_guard.py`, sent over ssh and run there. It watches the duck 50 times a second and stops
//! it on a lean, lost readings, heat, a flat battery, or when Geas or the Wi-Fi goes. Nothing is installed on the duck.
//!
//! Geas stands a duck up and walks it only while this guard runs and has agreed to that one move. It needs an ssh key on
//! the duck: a password is never asked for or passed on here.

use std::collections::{HashMap, VecDeque};
use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::{mpsc, oneshot};
use tokio::time::{interval, sleep, timeout, Instant};

use crate::{clip, lock, Service};

const CODE: &str = include_str!("duck_guard.py");
/// Reads the program as one JSON line, byte by byte, so that the orders behind it stay in the pipe.
const LOADER: &str = r#"python3 -I -u -c 'import json;f=open(0,"rb",0,closefd=False);exec(compile(json.loads(f.readline()),"duck_guard","exec"),{"__name__":"__main__"})'"#;
/// The account of the microDuck SD card.
const USER: &str = "radxa";
const BEAT: Duration = Duration::from_millis(500);
/// The guard reports five times a second.
const FRESH: Duration = Duration::from_millis(1500);
const AGAIN: Duration = Duration::from_secs(4);

struct Order {
    v: Value,
    answer: Option<oneshot::Sender<Result<(), String>>>,
}

struct Seen {
    /// waiting, starting, on, off
    phase: &'static str,
    why: String,
    state: Value,
    at: Option<Instant>,
    events: VecDeque<Value>,
    last: Value,
}

pub struct Guard {
    orders: mpsc::UnboundedSender<Order>,
    inbox: Mutex<Option<mpsc::UnboundedReceiver<Order>>>,
    seen: Mutex<Seen>,
}

impl Default for Guard {
    fn default() -> Self {
        let (orders, inbox) = mpsc::unbounded_channel();
        let seen = Seen { phase: "waiting", why: String::new(), state: Value::Null, at: None, events: VecDeque::new(), last: Value::Null };
        Self { orders, inbox: Mutex::new(Some(inbox)), seen: Mutex::new(seen) }
    }
}

impl Guard {
    /// What the guard sees now; nothing when it does not run or its last word is old.
    fn now(&self) -> Option<Value> {
        let x = lock(&self.seen);
        (x.phase == "on" && x.at.is_some_and(|t| t.elapsed() < FRESH)).then(|| x.state.clone())
    }

    /// off, on, armed, rising, standing, balance, walk, sit, easing
    pub fn phase(&self) -> Option<String> {
        self.now().and_then(|s| s["phase"].as_str().map(Into::into))
    }

    pub fn is(&self, key: &str, v: &Value) -> bool {
        self.now().is_some_and(|s| &s[key] == v)
    }

    pub fn straight_walk(&self) -> bool {
        self.now().is_some_and(|s| s["walk"]["straight"] == true)
    }

    pub fn view(&self) -> Value {
        let x = lock(&self.seen);
        let mut v = json!({ "on": x.phase == "on" && x.at.is_some_and(|t| t.elapsed() < FRESH), "phase": x.phase, "why": x.why, "events": x.events, "last": x.last });
        if v["on"] == true {
            v["sees"] = x.state.clone();
        }
        v
    }

    /// Why nothing can be asked of it.
    fn missing(&self) -> String {
        let x = lock(&self.seen);
        match x.phase {
            "off" => format!("The automatic stop is not running on the duck, so Geas does not move it. {}", x.why),
            _ => "The automatic stop is still starting on the duck. Try again in a few seconds.".into(),
        }
    }

    pub async fn ask(&self, v: Value, long: Duration) -> Result<(), String> {
        if self.now().is_none() {
            return Err(self.missing());
        }
        let (tx, rx) = oneshot::channel();
        let _ = self.orders.send(Order { v, answer: Some(tx) });
        timeout(long, rx).await.ok().and_then(Result::ok).unwrap_or_else(|| Err("The automatic stop on the duck did not answer.".into()))
    }

    /// Say it and do not wait. Used beside an E-STOP, which goes its own ways.
    pub fn tell(&self, v: Value) {
        if self.now().is_some() {
            let _ = self.orders.send(Order { v, answer: None });
        }
    }

    fn lost(&self, why: String) {
        let mut x = lock(&self.seen);
        (x.phase, x.why, x.at) = ("off", why, None);
    }
}

/// Whether a walk stands with straight legs, by the name of its training task.
pub fn straight(task: &Value) -> bool {
    task.as_str().is_some_and(|t| t.to_lowercase().replace('-', "").contains("zeropose"))
}

fn plain(err: &str, host: &str) -> String {
    let last = err.lines().rev().map(str::trim).find(|l| !l.is_empty()).unwrap_or("");
    let low = err.to_lowercase();
    if low.contains("permission denied") {
        format!("Geas has no key for the duck's computer yet. Run this once in Terminal and type the duck's ssh password there: ssh-copy-id {USER}@{host}")
    } else if low.contains("host key verification failed") || low.contains("identification has changed") {
        format!("This duck's computer is not the one this Mac or PC knows by that name, for example after writing its SD card again. If that is so, run: ssh-keygen -R {host}")
    } else if low.contains("python3") && low.contains("not found") {
        "The duck's computer has no Python.".into()
    } else if last.is_empty() {
        "The connection ended.".into()
    } else {
        clip(last, 200)
    }
}

/// Keep the guard running on this duck. Start it only when the duck is connected, so that `ready` says when.
pub async fn keep(s: &Service, g: &Guard, name: impl Fn() -> String, host: &str, ready: impl Fn() -> bool) {
    let Some(mut inbox) = lock(&g.inbox).take() else { return };
    loop {
        if !ready() {
            sleep(Duration::from_millis(300)).await;
            continue;
        }
        {
            let mut x = lock(&g.seen);
            if x.phase == "waiting" {
                x.phase = "starting";
            }
        }
        let was = lock(&g.seen).why.clone();
        let why = run(s, g, &name, host, &mut inbox).await;
        if why != was {
            s.log(&format!("{}: the automatic stop does not run on the duck: {why}", name()), "warn", &name(), "duck");
        }
        g.lost(why.clone());
        while let Ok(o) = inbox.try_recv() {
            if let Some(a) = o.answer {
                let _ = a.send(Err(why.clone()));
            }
        }
        sleep(AGAIN).await;
    }
}

async fn run(s: &Service, g: &Guard, name: &impl Fn() -> String, host: &str, inbox: &mut mpsc::UnboundedReceiver<Order>) -> String {
    let mut c = Command::new(&s.0.ssh);
    c.args(["-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=1", "-o", "ServerAliveCountMax=2"]);
    c.args(["-l", USER, "--", host, LOADER]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
    #[cfg(windows)]
    c.creation_flags(0x0800_0000); // no console window
    let mut child = match c.spawn() {
        Ok(c) => c,
        Err(e) => return format!("This computer could not start ssh: {e}"),
    };
    let (Some(mut to), Some(from), Some(mut err)) = (child.stdin.take(), child.stdout.take(), child.stderr.take()) else { return "ssh has no pipes".into() };
    let errors = tokio::spawn(async move {
        let mut t = Vec::new();
        let _ = (&mut err).take(1 << 16).read_to_end(&mut t).await;
        String::from_utf8_lossy(&t).into_owned()
    });
    let mut waiting: HashMap<u64, oneshot::Sender<Result<(), String>>> = HashMap::new();
    let mut lines = BufReader::new(from).lines();
    let mut beat = interval(BEAT);
    let mut n = 0u64;
    let mut ok = to.write_all(format!("{}\n", json!(CODE)).as_bytes()).await.is_ok();
    while ok {
        tokio::select! {
            l = lines.next_line() => match l {
                Ok(Some(l)) => hear(s, g, name, &serde_json::from_str(&l).unwrap_or_default(), &mut waiting),
                _ => break,
            },
            Some(o) = inbox.recv() => {
                n += 1;
                let mut v = o.v;
                v["id"] = n.into();
                if let Some(a) = o.answer {
                    waiting.insert(n, a);
                }
                ok = to.write_all(format!("{v}\n").as_bytes()).await.is_ok();
            }
            _ = beat.tick() => ok = to.write_all(b"{\"do\":\"hb\"}\n").await.is_ok(),
        }
    }
    drop(to);
    let _ = timeout(Duration::from_secs(1), child.wait()).await;
    let _ = child.start_kill();
    plain(&errors.await.unwrap_or_default(), host)
}

fn hear(s: &Service, g: &Guard, name: &impl Fn() -> String, v: &Value, waiting: &mut HashMap<u64, oneshot::Sender<Result<(), String>>>) {
    match v["t"].as_str() {
        Some("state") => {
            let mut x = lock(&g.seen);
            (x.phase, x.at) = ("on", Some(Instant::now()));
            x.why.clear();
            x.state = v.clone();
        }
        Some("answer") => {
            if let Some(a) = v["id"].as_u64().and_then(|id| waiting.remove(&id)) {
                let _ = a.send(if v["ok"] == true { Ok(()) } else { Err(clip(v["why"].as_str().unwrap_or("The duck did not confirm it. Look at the duck."), 400)) });
            }
        }
        Some("event") => {
            let (text, bad) = (clip(v["text"].as_str().unwrap_or(""), 300), v["bad"] == true);
            {
                let mut x = lock(&g.seen);
                let n = x.events.back().and_then(|e| e["n"].as_u64()).unwrap_or(0) + 1;
                x.events.push_back(json!({ "n": n, "text": text, "bad": bad }));
                if x.events.len() > 6 {
                    x.events.pop_front();
                }
            }
            s.log(&format!("{}: {text}", name()), if bad { "warn" } else { "info" }, &name(), "duck");
        }
        Some("move") => lock(&g.seen).last = v.clone(),
        _ => {}
    }
}
