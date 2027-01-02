// SPDX-License-Identifier: Apache-2.0
//! The Geas app's local service: which devices the user has, the stop-all latch, one log for all of them, and new
//! releases. It runs inside the app and serves the app's page. Real-time work (arms, cameras) is not here.
//!
//! Who may do what:
//! - Only this computer can send commands. Other computers (when `lan` lets them connect at all) can watch: GET and
//!   the event stream, nothing else.
//! - On this computer, a command must come from Geas's own page (same Origin) or carry the app's token, so another
//!   website open in a browser cannot press buttons here.
//! - The Host header must name this service, which stops DNS-rebinding tricks.

mod computer;
mod ducks;
mod guard;
mod guide;
mod link;
mod version;

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{ConnectInfo, DefaultBodyLimit, Path as Param, Request, State};
use axum::http::{header, HeaderMap, Method, StatusCode, Uri};
use axum::middleware::{from_fn_with_state, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, patch, post};
use axum::Router;
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::sync::broadcast;

pub use ducks::valid_host;
pub use guide::link as guide_link;
pub use version::Build;

const KEEP: usize = 2000;
const UPDATE_EVERY: f64 = 3600.0;

/// Asks a duck's address whether a Studio answers there.
pub type Probe = Arc<dyn Fn(&str, Duration) -> Value + Send + Sync>;
/// The list of releases, as GitHub sends it.
pub type Fetch = Arc<dyn Fn() -> Result<String, String> + Send + Sync>;

pub struct Options {
    /// Where the user's files are: ducks.json, duck-checks/, duck-build.json, settings.json, studio-log.jsonl.
    pub data: PathBuf,
    /// The app's screens.
    pub ui: PathBuf,
    /// 0: any free port.
    pub port: u16,
    pub token: Option<String>,
    /// Let other computers watch (never control).
    pub lan: bool,
    pub build: Build,
    /// Where a duck's Studio answers.
    pub duck_port: u16,
    /// The ssh program, for the guard on a duck.
    pub ssh: PathBuf,
    pub probe: Probe,
    pub fetch: Fetch,
}

impl Options {
    pub fn new(data: PathBuf, ui: PathBuf, build: Build) -> Self {
        let v = build.version.clone();
        Self {
            data,
            ui,
            port: 0,
            token: None,
            lan: false,
            build,
            duck_port: ducks::PORT,
            ssh: std::env::var_os("GEAS_SSH").map_or_else(|| "ssh".into(), PathBuf::from),
            probe: Arc::new(ducks::probe),
            fetch: Arc::new(move || version::fetch_releases(&v)),
        }
    }
}

#[derive(Default)]
struct Log {
    items: VecDeque<Value>,
    seq: u64,
}

#[derive(Default)]
struct EStop {
    latched: bool,
    at: Option<f64>,
    source: Option<String>,
    results: Vec<Value>,
}

struct Inner {
    o: Options,
    port: u16,
    changelog: PathBuf,
    log: Mutex<Log>,
    estop: Mutex<EStop>,
    ssh: PathBuf,
    ducks: Mutex<ducks::Ducks>,
    checks: computer::Checks,
    links: link::Links,
    building: Mutex<guide::Build>,
    check_updates: Mutex<bool>,
    update: Mutex<Option<Value>>,
    checking: tokio::sync::Mutex<()>,
    events: broadcast::Sender<Arc<str>>,
}

/// A running service. Cheap to clone; it lives until the program ends.
#[derive(Clone)]
pub struct Service(Arc<Inner>);

/// A lock that a panic elsewhere cannot close: stopping has to keep working.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn now() -> f64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

fn clip(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// Write beside the file, then swap, so a crash never leaves half a file.
fn save_json(path: &Path, v: &Value) -> Result<(), String> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(v).unwrap_or_default())
        .and_then(|()| std::fs::rename(&tmp, path))
        .map_err(|e| format!("Could not save {}: {e}", path.display()))
}

/// One data folder per user, never inside the app.
pub fn default_data_dir() -> PathBuf {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let home = || env("HOME").or_else(|| env("USERPROFILE")).unwrap_or_else(std::env::temp_dir);
    env("ARMATURE_STUDIO_DATA").unwrap_or_else(|| {
        if cfg!(target_os = "macos") {
            home().join("Library/Application Support/Armature Studio")
        } else if cfg!(windows) {
            env("APPDATA").unwrap_or_else(|| home().join("AppData/Roaming")).join("Armature Studio")
        } else {
            env("XDG_DATA_HOME").unwrap_or_else(|| home().join(".local/share")).join("armature-studio")
        }
    })
}

/// Start the service on its own thread. It is ready to answer when this returns.
pub fn start(o: Options) -> Result<Service, String> {
    std::fs::create_dir_all(&o.data).map_err(|e| format!("{}: {e}", o.data.display()))?;
    if !o.ui.join("index.html").is_file() {
        return Err(format!("the app's screens are not in {}", o.ui.display()));
    }
    let listener = TcpListener::bind((if o.lan { "0.0.0.0" } else { "127.0.0.1" }, o.port)).map_err(|e| e.to_string())?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    // In the app: CHANGELOG.md next to ui/. In a checkout: the repo's, two folders above apps/geas.
    let here = o.ui.canonicalize().unwrap_or_else(|_| o.ui.clone());
    let beside = here.parent().map(|p| p.join("CHANGELOG.md")).unwrap_or_default();
    let changelog = Some(beside.clone())
        .into_iter()
        .chain(here.ancestors().nth(3).map(|p| p.join("CHANGELOG.md")))
        .find(|p| p.is_file())
        .unwrap_or(beside);
    let settings = std::fs::read(o.data.join("settings.json")).ok().and_then(|t| serde_json::from_slice::<Value>(&t).ok());
    let s = Service(Arc::new(Inner {
        port,
        changelog,
        log: Mutex::default(),
        estop: Mutex::default(),
        ssh: o.ssh.clone(),
        ducks: Mutex::new(ducks::Ducks::load(ducks::file(&o.data))),
        checks: computer::Checks::new(o.data.join("duck-checks"), o.duck_port),
        links: link::Links::new(o.duck_port),
        building: Mutex::new(guide::Build::load(o.data.join("duck-build.json"))),
        check_updates: Mutex::new(settings.and_then(|v| v["check_updates"].as_bool()).unwrap_or(true)),
        update: Mutex::default(),
        checking: tokio::sync::Mutex::default(),
        events: broadcast::channel(500).0,
        o,
    }));
    let b = &s.0.o.build;
    let build: Vec<String> = [Some(b.channel().to_string()), b.commit.as_ref().map(|c| format!("commit {c}")), b.built.as_ref().map(|t| format!("built {t}"))]
        .into_iter()
        .flatten()
        .collect();
    s.log(&format!("Geas service {} started ({})", b.version, build.join(", ")), "info", "studio", "service");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_name("geas-service")
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    s.0.links.runs_on(runtime.handle().clone());
    let me = s.clone();
    std::thread::Builder::new()
        .name("geas-service".into())
        .spawn(move || {
            runtime.block_on(async move {
                let listener = tokio::net::TcpListener::from_std(listener).expect("a bound listener");
                if *lock(&me.0.check_updates) {
                    let s = me.clone();
                    tokio::spawn(async move { s.update_check(false).await });
                }
                let app = me.router().into_make_service_with_connect_info::<SocketAddr>();
                if let Err(e) = axum::serve(listener, app).await {
                    me.log(&format!("The service stopped: {e}"), "error", "studio", "service");
                }
            })
        })
        .map_err(|e| e.to_string())?;
    Ok(s)
}

/// Does this build work: the screens are there, the service answers, and a stop latches? Never asks GitHub and
/// never touches the user's files.
pub fn smoke_test(ui: PathBuf, build: Build) -> Result<String, String> {
    let data = std::env::temp_dir().join(format!("geas-smoke-{}", std::process::id()));
    let version = build.version.clone();
    let mut o = Options::new(data.clone(), ui, build);
    o.fetch = Arc::new(|| Ok("[]".into()));
    let ask = |port: u16, path: &str| -> Result<String, String> {
        let mut c = std::net::TcpStream::connect(("127.0.0.1", port)).map_err(|e| e.to_string())?;
        let mut t = String::new();
        c.set_read_timeout(Some(Duration::from_secs(10)))
            .and_then(|()| c.write_all(format!("GET {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n\r\n").as_bytes()))
            .and_then(|()| c.read_to_string(&mut t))
            .map_err(|e| e.to_string())?;
        Ok(t)
    };
    let result = start(o).and_then(|s| {
        // With nothing connected a stop would not latch, so report one device, as the app does.
        s.stop_all("smoke", &[json!({ "id": "smoke", "name": "Smoke test", "ok": true, "result": "stopped" })]);
        Ok((ask(s.port(), "/")?, ask(s.port(), "/api/estop")?))
    });
    let _ = std::fs::remove_dir_all(data);
    let (page, stop) = result?;
    if !page.contains("<title>Geas</title>") || !stop.contains("\"latched\":true") {
        return Err("smoke test FAILED".into());
    }
    Ok(format!("smoke test passed: version {version}"))
}

impl Service {
    pub fn port(&self) -> u16 {
        self.0.port
    }

    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}/", self.0.port)
    }

    /// Add a line to the log: kept in memory for the screens and appended to a file.
    pub fn log(&self, message: &str, level: &str, device: &str, source: &str) -> Value {
        let level = if ["info", "warn", "error"].contains(&level) { level } else { "info" };
        let mut log = lock(&self.0.log);
        log.seq += 1;
        let item = json!({ "seq": log.seq, "t": now(), "level": level, "device": clip(device, 80),
                           "source": clip(source, 40), "message": clip(message, 2000) });
        log.items.push_back(item.clone());
        if log.items.len() > KEEP {
            log.items.pop_front();
        }
        // A log that cannot be written never gets in the way of what is logged.
        let _ = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.0.o.data.join("studio-log.jsonl"))
            .and_then(|mut f| f.write_all(format!("{item}\n").as_bytes()));
        self.tell(json!({ "type": "log", "item": item }));
        item
    }

    fn tell(&self, event: Value) {
        let _ = self.0.events.send(event.to_string().into());
    }

    pub fn estop(&self) -> Value {
        let e = lock(&self.0.estop);
        // `devices`: what this service itself can stop, next to the app's arms and windows.
        json!({ "latched": e.latched, "at": e.at, "source": e.source, "results": e.results, "devices": self.0.links.connected().len() })
    }

    fn duck_name(&self, id: &str) -> String {
        lock(&self.0.ducks).get(id).and_then(|d| d["nickname"].as_str().map(Into::into)).unwrap_or_else(|| "microDuck".into())
    }

    /// Is this duck connected to Geas itself, so that its E-STOP goes straight to it?
    pub fn duck_linked(&self, id: &str) -> bool {
        self.0.links.connected().iter().any(|l| l.is(id))
    }

    /// What a duck confirmed after a stop, in the log and, after Stop all, in the banner.
    fn stop_result(&self, id: &str, ok: bool, text: &str) {
        let name = self.duck_name(id);
        self.log(&format!("{name}: {text}"), if ok { "warn" } else { "error" }, &name, "estop");
        let changed = lock(&self.0.estop).results.iter_mut().find(|r| r["device"] == id).map(|r| {
            r["ok"] = ok.into();
            r["result"] = clip(text, 200).into();
        });
        if changed.is_some() {
            self.tell(json!({ "type": "estop", "estop": self.estop() }));
        }
    }

    /// Stop the ducks Geas is connected to, and keep the latch and what each device answered. The app stops the arms
    /// and the ducks in windows itself. With nothing connected there was nothing to stop, so nothing latches.
    pub fn stop_all(&self, source: &str, devices: &[Value]) -> Value {
        let ducks = link::stop_all(self);
        self.keep_stop(source, devices, ducks)
    }

    /// The same, for an app that told the ducks to stop first (`stop_ducks`) and then waited for its arms.
    pub fn stop_ducks(&self) -> Vec<Value> {
        link::stop_all(self)
    }

    pub fn keep_stop(&self, source: &str, devices: &[Value], ducks: Vec<Value>) -> Value {
        let source = clip(source, 40);
        let text = |r: &Value, k: &str, or: &str, n: usize| clip(r[k].as_str().unwrap_or(or), n);
        // A duck that is connected and also has its window open is one duck.
        let twice = |r: &Value| ducks.iter().any(|d| r["id"] == format!("duck-{}", d["id"].as_str().unwrap_or("")));
        let results: Vec<Value> = ducks
            .iter()
            .chain(devices.iter().filter(|r| !twice(r)))
            .take(32)
            .filter(|r| r.is_object())
            .map(|r| {
                json!({ "device": text(r, "id", "duck", 40), "name": text(r, "name", "microDuck", 40),
                        "ok": r["ok"].as_bool() == Some(true), "result": text(r, "result", "", 200) })
            })
            .collect();
        if results.is_empty() {
            self.log(&format!("Stop all from {source}: nothing to stop, no hardware is connected"), "info", "all", "estop");
            let mut st = self.estop();
            st["nothing"] = true.into();
            self.tell(json!({ "type": "estop", "estop": st }));
            return st;
        }
        let failed = results.iter().any(|r| r["ok"] == false);
        let told: Vec<String> = results.iter().map(|r| format!("{} {}", r["name"].as_str().unwrap_or(""), r["result"].as_str().unwrap_or(""))).collect();
        *lock(&self.0.estop) = EStop { latched: true, at: Some(now()), source: Some(source.clone()), results };
        let st = self.estop();
        self.tell(json!({ "type": "estop", "estop": st }));
        self.log(&format!("Stop all from {source}: {}", told.join(", ")), if failed { "error" } else { "warn" }, "all", "estop");
        st
    }

    fn reset(&self) -> Value {
        let was = {
            let mut e = lock(&self.0.estop);
            e.results.clear();
            std::mem::take(&mut e.latched)
        };
        if was {
            self.log("Stop all reset by button", "info", "all", "estop");
        }
        let st = self.estop();
        self.tell(json!({ "type": "estop", "estop": st }));
        st
    }

    /// Ask GitHub at most once an hour unless `force`; remembers the last answer. Never fails: it says why.
    async fn update_check(&self, force: bool) -> Value {
        let _one = self.0.checking.lock().await;
        let last = lock(&self.0.update).clone();
        if let Some(l) = last.as_ref().filter(|l| !force && now() - l["checked_at"].as_f64().unwrap_or(0.0) < UPDATE_EVERY) {
            return l.clone();
        }
        let fetch = self.0.o.fetch.clone();
        let got = tokio::task::spawn_blocking(move || fetch()).await.unwrap_or_else(|e| Err(e.to_string()));
        let list = got.and_then(|t| serde_json::from_str::<Value>(&t).map_err(|e| e.to_string()));
        let current = &self.0.o.build.version;
        let (latest, error) = match list {
            Ok(r) => (self.0.o.build.latest(&r), None),
            Err(e) => (None, Some(clip(&format!("Couldn't reach GitHub ({e})"), 200))),
        };
        let v = latest.as_ref().and_then(|l| l["version"].as_str());
        let available = v.is_some_and(|v| version::newer(v, current));
        if available && last.is_none_or(|l| l["available"] != true) {
            self.log(&format!("Geas {} is available (you have {current})", v.unwrap_or("")), "info", "studio", "updates");
        }
        let r = json!({ "checked_at": now(), "current": current, "latest": latest, "available": available, "error": error });
        *lock(&self.0.update) = Some(r.clone());
        self.tell(json!({ "type": "update", "update": r }));
        r
    }

    async fn probe(&self, host: &str, timeout: Duration) -> Value {
        let (probe, h) = (self.0.o.probe.clone(), host.to_string());
        let ask = tokio::task::spawn_blocking(move || probe(&h, timeout));
        // Looking up a name can take the system longer than the limit; do not wait for it.
        match tokio::time::timeout(timeout + Duration::from_millis(250), ask).await {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => json!({ "ok": false, "why": e.to_string() }),
            Err(_) => ducks::slow(host, timeout),
        }
    }

    fn router(&self) -> Router {
        Router::new()
            .route("/", get(index))
            .route("/api/health", get(health))
            .route("/api/about", get(about))
            .route("/api/settings", get(settings_get).patch(settings_patch))
            .route("/api/updates", get(updates_get))
            .route("/api/updates/check", post(updates_check))
            .route("/api/catalog", get(catalog))
            .route("/api/devices", get(devices))
            .route("/api/ducks/probe", post(duck_probe))
            .route("/api/ducks", post(duck_add))
            .route("/api/ducks/{id}", patch(duck_patch).delete(duck_delete))
            .route("/api/ducks/{id}/status", get(duck_status))
            .route("/api/ducks/{id}/computer", get(duck_computer))
            .route("/api/ducks/{id}/computer/check", post(duck_check_start))
            .route("/api/ducks/{id}/computer/stop", post(duck_check_stop))
            .route("/api/ducks/{id}/ready", get(duck_ready))
            .route("/api/ducks/{id}/link", post(link_open).delete(link_close))
            .route("/api/ducks/{id}/live", get(link_live))
            .route("/api/ducks/{id}/signin", post(link_sign_in))
            .route("/api/ducks/{id}/estop", post(link_estop))
            .route("/api/ducks/{id}/do", post(link_do))
            .route("/api/ducks/{id}/drive", post(link_drive))
            .route("/api/ducks/{id}/look-anew", post(link_look_anew))
            .route("/api/ducks/{id}/walks", get(walks_get))
            .route("/api/ducks/{id}/walks/use", post(walks_use))
            .route("/api/ducks/{id}/walks/import", post(walks_import).layer(DefaultBodyLimit::max(link::LARGEST)))
            .route("/api/build", get(build_get).post(build_post))
            .route("/api/estop", get(estop_get).post(estop_post))
            .route("/api/estop/reset", post(estop_reset))
            .route("/api/logs", get(logs).post(log_post))
            .route("/ws/events", get(events))
            .fallback_service(tower_http::services::ServeDir::new(&self.0.o.ui).append_index_html_on_directories(false))
            .layer(from_fn_with_state(self.clone(), guard))
            .layer(DefaultBodyLimit::max(1 << 20))
            .with_state(self.clone())
    }
}

// ---------- who may do what ----------

/// Same length of work whatever differs.
fn same_secret(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

/// Why this request is refused, if it is.
fn refuse(s: &Inner, peer: SocketAddr, method: &Method, uri: &Uri, headers: &HeaderMap) -> Option<(StatusCode, &'static str)> {
    if !uri.path().starts_with("/api/") && !uri.path().starts_with("/ws/") {
        return None;
    }
    let own = |h: &str| ["127.0.0.1", "localhost", "[::1]"].iter().any(|n| h == format!("{n}:{}", s.port));
    let text = |k: &str| headers.get(k).map(|v| v.to_str().unwrap_or("?"));
    if !s.o.lan && !text("host").is_some_and(own) {
        return Some((StatusCode::MISDIRECTED_REQUEST, "Wrong host"));
    }
    if [Method::GET, Method::HEAD, Method::OPTIONS].contains(method) {
        return None;
    }
    if !peer.ip().is_loopback() {
        return Some((StatusCode::FORBIDDEN, "Other computers can watch but not control"));
    }
    let from_us = text("origin").is_none_or(|o| own(o.split_once("//").map_or(o, |(_, h)| h)));
    let has_token = s.o.token.as_deref().is_some_and(|t| same_secret(text("x-armature-token").unwrap_or("").as_bytes(), t.as_bytes()));
    (!from_us && !has_token).then_some((StatusCode::FORBIDDEN, "Commands only from Studio itself"))
}

async fn guard(State(s): State<Service>, ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request, next: Next) -> Response {
    match refuse(&s.0, peer, req.method(), req.uri(), req.headers()) {
        Some((status, why)) => fail(status, why),
        None => next.run(req).await,
    }
}

// ---------- answers ----------

fn reply(status: StatusCode, v: &Value) -> Response {
    (status, [(header::CONTENT_TYPE, "application/json; charset=utf-8")], v.to_string()).into_response()
}

/// `{"ok": true, ...v}`
fn ok(v: Value) -> Response {
    let mut o = json!({ "ok": true });
    if let (Some(o), Value::Object(v)) = (o.as_object_mut(), v) {
        o.extend(v);
    }
    reply(StatusCode::OK, &o)
}

fn fail(status: StatusCode, why: &str) -> Response {
    reply(status, &json!({ "ok": false, "error": why }))
}

const BAD: StatusCode = StatusCode::BAD_REQUEST;

/// The JSON object in a request, or the answer that says there is none.
#[allow(clippy::result_large_err)]
fn object(body: &Bytes) -> Result<Value, Response> {
    serde_json::from_slice::<Value>(body).ok().filter(Value::is_object).ok_or_else(|| fail(BAD, "Expected a JSON object"))
}

fn no_duck() -> Response {
    fail(StatusCode::NOT_FOUND, "No such duck")
}

type S = State<Service>;

async fn index(State(s): S) -> Response {
    match std::fs::read(s.0.o.ui.join("index.html")) {
        Ok(page) => ([(header::CONTENT_TYPE, "text/html; charset=utf-8"), (header::CACHE_CONTROL, "no-store")], page).into_response(),
        Err(e) => fail(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

async fn health(State(s): S) -> Response {
    let b = &s.0.o.build;
    ok(json!({ "service": "armature-studio", "version": b.version, "channel": b.channel(), "pid": std::process::id() }))
}

fn settings(s: &Service) -> Value {
    json!({ "check_updates": *lock(&s.0.check_updates) })
}

async fn about(State(s): S) -> Response {
    let mut a = s.0.o.build.about(&s.0.changelog);
    a["settings"] = settings(&s);
    ok(a)
}

async fn settings_get(State(s): S) -> Response {
    ok(settings(&s))
}

async fn settings_patch(State(s): S, body: Bytes) -> Response {
    let changes = match object(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    for (k, v) in changes.as_object().into_iter().flatten() {
        match (k.as_str(), v.as_bool()) {
            ("check_updates", Some(on)) => *lock(&s.0.check_updates) = on,
            _ => return fail(BAD, &format!("Unknown or invalid setting: {}", clip(k, 80))),
        }
    }
    match save_json(&s.0.o.data.join("settings.json"), &settings(&s)) {
        Ok(()) => ok(settings(&s)),
        Err(e) => fail(BAD, &e),
    }
}

/// The last update check (no network call).
async fn updates_get(State(s): S) -> Response {
    ok(json!({ "update": *lock(&s.0.update), "enabled": *lock(&s.0.check_updates) }))
}

/// Check GitHub now (a command, so only Geas itself can make this computer reach out).
async fn updates_check(State(s): S) -> Response {
    ok(json!({ "update": s.update_check(true).await }))
}

/// The kinds of hardware Geas knows, how each connects and whether this build drives it yet.
async fn catalog() -> Response {
    let kind = |id, name, detail, transport, family, ready| json!({ "id": id, "name": name, "detail": detail, "transport": transport, "family": family, "ready": ready });
    let later = |mut k: Value| {
        k["later"] = true.into();
        k
    };
    ok(json!({ "kinds": [
        kind("microduck", "microDuck", "Armature Duck 2.0, over Wi-Fi", "network", "robot", true),
        kind("so101", "SO-101 leader + follower", "Feetech STS3215, USB", "usb", "arm", true),
        kind("piper_7dof", "Piper + 7-DOF leader", "AgileX Piper on CAN, USB leader", "can", "arm", false),
        kind("hiwonder_so101", "Hiwonder SO-101", "Hiwonder bus servos (HX-30HM), USB", "usb", "arm", false),
        later(kind("so102", "SO-102", "Coming later", "usb", "arm", false)),
        later(kind("i2rt_yam", "I2RT YAM", "Coming later", "can", "arm", false)),
    ] }))
}

async fn devices(State(s): S) -> Response {
    // Arms are the app's own (arms.rs); its page asks the app for them.
    ok(json!({ "ducks": lock(&s.0.ducks).items, "arms": [], "estop": s.estop() }))
}

async fn duck_probe(State(s): S, body: Bytes) -> Response {
    match object(&body) {
        Ok(v) => reply(StatusCode::OK, &s.probe(v["host"].as_str().unwrap_or("").trim(), Duration::from_secs(3)).await),
        Err(r) => r,
    }
}

async fn duck_add(State(s): S, body: Bytes) -> Response {
    let v = match object(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let host = v["host"].as_str().unwrap_or("").trim().to_string();
    let found = s.probe(&host, Duration::from_secs(3)).await;
    if found["ok"] != true && v["force"].as_bool() != Some(true) {
        return fail(BAD, found["why"].as_str().unwrap_or("No answer"));
    }
    let added = lock(&s.0.ducks).add(&host, v["nickname"].as_str());
    match added {
        Err(e) => fail(BAD, &e),
        Ok((d, new)) => {
            if new {
                let (name, host) = (d["nickname"].as_str().unwrap_or(""), d["host"].as_str().unwrap_or(""));
                s.log(&format!("Added {name} at {host}"), "info", name, "studio");
            }
            s.tell(json!({ "type": "devices" }));
            ok(json!({ "duck": d }))
        }
    }
}

async fn duck_patch(State(s): S, Param(id): Param<String>, body: Bytes) -> Response {
    let v = match object(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let renamed = lock(&s.0.ducks).rename(&id, v["nickname"].as_str().unwrap_or(""));
    match renamed {
        None => no_duck(),
        Some(Err(e)) => fail(BAD, &e),
        Some(Ok(d)) => {
            s.tell(json!({ "type": "devices" }));
            ok(json!({ "duck": d }))
        }
    }
}

async fn duck_delete(State(s): S, Param(id): Param<String>) -> Response {
    let removed = lock(&s.0.ducks).remove(&id);
    match removed {
        Err(e) => fail(BAD, &e),
        Ok(d) => {
            if let Some(d) = &d {
                s.0.checks.stop(&id).await;
                s.0.checks.forget(&id);
                s.0.links.forget(&id);
                let name = d["nickname"].as_str().unwrap_or("microDuck");
                s.log(&format!("Removed {name} ({})", d["host"].as_str().unwrap_or("")), "info", name, "studio");
            }
            s.tell(json!({ "type": "devices" }));
            reply(StatusCode::OK, &json!({ "ok": d.is_some() }))
        }
    }
}

async fn duck_status(State(s): S, Param(id): Param<String>) -> Response {
    let Some(d) = lock(&s.0.ducks).get(&id).cloned() else { return no_duck() };
    let found = s.probe(d["host"].as_str().unwrap_or(""), Duration::from_millis(2500)).await;
    ok(json!({ "duck": d, "probe": found, "linked": s.duck_linked(&id) }))
}

/// How well this duck's own computer keeps up: the running check, if any, and the last one.
async fn duck_computer(State(s): S, Param(id): Param<String>) -> Response {
    let known = lock(&s.0.ducks).get(&id).is_some();
    if known { ok(s.0.checks.view(&id)) } else { no_duck() }
}

async fn duck_check_start(State(s): S, Param(id): Param<String>, body: Bytes) -> Response {
    let Some(d) = lock(&s.0.ducks).get(&id).cloned() else { return no_duck() };
    let v = match object(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    match computer::start(&s, &d, v.get("minutes").unwrap_or(&json!(10))) {
        Ok(()) => ok(json!({})),
        Err(e) => fail(StatusCode::CONFLICT, &e),
    }
}

async fn duck_check_stop(State(s): S, Param(id): Param<String>) -> Response {
    let known = lock(&s.0.ducks).get(&id).is_some();
    if !known {
        return no_duck();
    }
    reply(StatusCode::OK, &json!({ "ok": s.0.checks.stop(&id).await }))
}

/// What the duck says about itself before a first walk. Reads only, like the computer check.
async fn duck_ready(State(s): S, Param(id): Param<String>) -> Response {
    let Some(d) = lock(&s.0.ducks).get(&id).cloned() else { return no_duck() };
    match computer::look(d["host"].as_str().unwrap_or(""), s.0.o.duck_port, s.0.links.cookie(&id)).await {
        Ok(state) => ok(json!({ "ready": guide::ready(&state) })),
        Err(e) => fail(StatusCode::BAD_GATEWAY, &e),
    }
}

// ---------- a duck's own screens (link.rs) ----------

/// The connection to this duck, or the answer that says there is none.
#[allow(clippy::result_large_err)]
fn linked(s: &Service, id: &str) -> Result<Arc<link::Link>, Response> {
    s.0.links.get(id).ok_or_else(|| fail(StatusCode::CONFLICT, "Geas is not connected to this duck"))
}

/// Nothing that could move a duck gets through while Stop all is on.
#[allow(clippy::result_large_err)]
fn not_stopped(s: &Service) -> Result<(), Response> {
    if lock(&s.0.estop).latched { Err(fail(StatusCode::CONFLICT, "Stop all is on. Reset it in the banner above first.")) } else { Ok(()) }
}

fn said(r: Result<Value, String>) -> Response {
    match r {
        Ok(v) => ok(if v.is_object() { v } else { json!({}) }),
        Err(e) => fail(StatusCode::CONFLICT, &e),
    }
}

async fn link_open(State(s): S, Param(id): Param<String>) -> Response {
    let Some(d) = lock(&s.0.ducks).get(&id).cloned() else { return no_duck() };
    ok(json!({ "live": link::open(&s, &d).view() }))
}

/// Disconnect. The duck keeps doing what it does, except walking on orders from here: that stops.
async fn link_close(State(s): S, Param(id): Param<String>) -> Response {
    let closed = s.0.links.close(&id);
    if closed {
        let name = s.duck_name(&id);
        s.log(&format!("Disconnected from {name}"), "info", &name, "duck");
        s.tell(json!({ "type": "estop", "estop": s.estop() }));
    }
    reply(StatusCode::OK, &json!({ "ok": closed }))
}

async fn link_live(State(s): S, Param(id): Param<String>) -> Response {
    ok(json!({ "live": s.0.links.get(&id).map(|l| l.view()) }))
}

async fn link_sign_in(State(s): S, Param(id): Param<String>, body: Bytes) -> Response {
    let Some(d) = lock(&s.0.ducks).get(&id).cloned() else { return no_duck() };
    let v = match object(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    said(link::sign_in(&s, &d, v["password"].as_str().unwrap_or("")).await.map(|()| Value::Null))
}

/// One duck's E-STOP. Answers when the duck has confirmed that its servos let go, or says that it did not.
async fn link_estop(State(s): S, Param(id): Param<String>) -> Response {
    let l = match linked(&s, &id) {
        Ok(l) => l,
        Err(r) => return r,
    };
    // Goes on even if the page that asked is gone.
    let me = s.clone();
    let done = tokio::spawn(async move {
        let (good, text) = link::stop(&me, &l).await;
        me.stop_result(&id, good, &text);
        (good, text)
    });
    let (good, text) = done.await.unwrap_or((false, "Geas failed to send the E-STOP. Cut the duck's power.".into()));
    reply(StatusCode::OK, &json!({ "ok": good, "result": text }))
}

async fn link_do(State(s): S, Param(id): Param<String>, body: Bytes) -> Response {
    let v = match object(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let what = v["do"].as_str().unwrap_or("").to_string();
    if what != "stop" && what != "off" {
        if let Err(r) = not_stopped(&s) {
            return r;
        }
    }
    let l = match linked(&s, &id) {
        Ok(l) => l,
        Err(r) => return r,
    };
    let r = l.act(&what, v["seconds"].as_f64().unwrap_or(2.0), v["holding"] == true).await;
    let name = s.duck_name(&id);
    let label = match what.as_str() {
        "stand" => "stand up",
        "balance" => "balance",
        "walk" => "walk forward",
        "back" => "walk back",
        "left" => "turn left",
        "right" => "turn right",
        "straight" => "legs straight, walk off",
        "sit" => "sit down",
        "stop" => "stop stepping",
        "off" => "motors off",
        "take_over" => "take over the controls",
        _ => "?",
    };
    match &r {
        Ok(_) => s.log(&format!("{name}: {label}"), "info", &name, "duck"),
        Err(e) => s.log(&format!("{name}: {label} refused: {e}"), "warn", &name, "duck"),
    };
    said(r)
}

/// Restart the duck's control program, so that it sees its straight legs.
async fn link_look_anew(State(s): S, Param(id): Param<String>) -> Response {
    let l = match not_stopped(&s).and_then(|()| linked(&s, &id)) {
        Ok(l) => l,
        Err(r) => return r,
    };
    let r = l.look_anew(&s).await;
    let name = s.duck_name(&id);
    match &r {
        Ok(_) => s.log(&format!("{name}: its control program started again with straight legs"), "info", &name, "duck"),
        Err(e) => s.log(&format!("{name}: its control program was not restarted: {e}"), "warn", &name, "duck"),
    };
    said(r)
}

async fn link_drive(State(s): S, Param(id): Param<String>, body: Bytes) -> Response {
    let v = match object(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let f = |k: &str| v[k].as_f64().unwrap_or(0.0);
    let l = match linked(&s, &id) {
        Ok(l) => l,
        Err(r) => return r,
    };
    if let Err(r) = not_stopped(&s) {
        let _ = l.drive(0.0, 0.0, 0.0);
        return r;
    }
    said(l.drive(f("forward"), f("left"), f("turn")).map(|()| Value::Null))
}

async fn walks_get(State(s): S, Param(id): Param<String>) -> Response {
    match linked(&s, &id) {
        Ok(l) => said(l.walks(&s).await),
        Err(r) => r,
    }
}

async fn walks_use(State(s): S, Param(id): Param<String>, body: Bytes) -> Response {
    let v = match object(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let l = match linked(&s, &id) {
        Ok(l) => l,
        Err(r) => return r,
    };
    let r = l.use_walk(&s, v["id"].as_str().unwrap_or("")).await;
    let name = s.duck_name(&id);
    match &r {
        Ok(w) => {
            let now = w["items"].as_array().into_iter().flatten().find(|i| i["in_use"] == true).and_then(|i| i["name"].as_str()).unwrap_or("?");
            s.log(&format!("{name} now uses the walk \"{now}\""), "info", &name, "duck");
        }
        Err(e) => {
            s.log(&format!("{name} did not change its walk: {e}"), "warn", &name, "duck");
        }
    }
    said(r)
}

async fn walks_import(State(s): S, Param(id): Param<String>, uri: Uri, body: Bytes) -> Response {
    let l = match linked(&s, &id) {
        Ok(l) => l,
        Err(r) => return r,
    };
    let file = uri.query().unwrap_or("").split('&').find_map(|p| p.strip_prefix("file=")).unwrap_or("").to_string();
    let r = l.import(&s, &file, body.to_vec()).await;
    let name = s.duck_name(&id);
    match &r {
        Ok(_) => s.log(&format!("{name} has a new walk from {}", clip(&file, 80)), "info", &name, "duck"),
        Err(e) => s.log(&format!("{name} did not take {}: {e}", clip(&file, 80)), "warn", &name, "duck"),
    };
    said(r)
}

/// The guide to building a duck, with how far this person is.
async fn build_get(State(s): S) -> Response {
    ok(lock(&s.0.building).view())
}

async fn build_post(State(s): S, body: Bytes) -> Response {
    let v = match object(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let (changed, view) = {
        let mut b = lock(&s.0.building);
        (b.change(&v), b.view())
    };
    match changed {
        Ok(()) => {
            s.tell(json!({ "type": "build" }));
            ok(view)
        }
        Err(e) => fail(BAD, &e),
    }
}

async fn estop_get(State(s): S) -> Response {
    ok(s.estop())
}

/// Stop all, as told by the app: what it stopped itself in the duck windows ("duck") and the arms ("arms").
/// A stop with a body that cannot be read is still a stop.
async fn estop_post(State(s): S, body: Bytes) -> Response {
    let v: Value = serde_json::from_slice(&body).unwrap_or_default();
    let devices: Vec<Value> = ["duck", "arms"].iter().filter_map(|k| v[*k].as_array()).flatten().cloned().collect();
    ok(s.stop_all(v["source"].as_str().unwrap_or("button"), &devices))
}

async fn estop_reset(State(s): S) -> Response {
    ok(s.reset())
}

async fn logs(State(s): S, uri: Uri) -> Response {
    let since = uri.query().unwrap_or("").split('&').find_map(|p| p.strip_prefix("since=")?.parse::<u64>().ok()).unwrap_or(0);
    let log = lock(&s.0.log);
    let items: Vec<&Value> = log.items.iter().filter(|i| i["seq"].as_u64() > Some(since)).collect();
    ok(json!({ "items": items[items.len().saturating_sub(500)..], "seq": log.seq }))
}

async fn log_post(State(s): S, body: Bytes) -> Response {
    let v = match object(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let t = |k: &str, or: &'static str| v[k].as_str().unwrap_or(or).to_string();
    ok(json!({ "item": s.log(&t("message", ""), &t("level", "info"), &t("device", "studio"), &t("source", "app")) }))
}

async fn events(State(s): S, up: WebSocketUpgrade) -> Response {
    up.on_upgrade(move |ws| watch(s, ws))
}

/// The event stream is watch-only: what a page sends is ignored.
async fn watch(s: Service, ws: WebSocket) {
    let mut events = s.0.events.subscribe();
    let (mut out, mut inp) = ws.split();
    let hello = json!({ "type": "hello", "version": s.0.o.build.version, "estop": s.estop(), "seq": lock(&s.0.log).seq });
    if out.send(Message::Text(hello.to_string().into())).await.is_err() {
        return;
    }
    let mut beat = tokio::time::interval(Duration::from_secs(20));
    let mut heard = Instant::now();
    loop {
        let msg = tokio::select! {
            e = events.recv() => match e {
                Ok(e) => Message::Text((&*e).into()),
                // A page that cannot keep up misses lines, never holds anyone up.
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return,
            },
            m = inp.next() => match m {
                Some(Ok(Message::Close(_)) | Err(_)) | None => return,
                Some(Ok(_)) => {
                    heard = Instant::now();
                    continue;
                }
            },
            _ = beat.tick() => {
                if heard.elapsed() > Duration::from_secs(50) {
                    return;
                }
                Message::Ping(Bytes::new())
            }
        };
        if out.send(msg).await.is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests;
