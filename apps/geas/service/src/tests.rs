// SPDX-License-Identifier: Apache-2.0
//! Who may send commands, stop-all latching, ducks, logs, versions and updates. The same cases the Python service
//! was held to, over real connections.

use super::*;
use std::net::TcpStream;
use tokio_tungstenite::tungstenite;
use std::sync::atomic::{AtomicU32, Ordering};

const RELEASES: &str = r####"[
 {"tag_name": "v99.0.0-beta.1", "prerelease": true, "draft": false, "html_url": "https://x/beta", "body": "beta"},
 {"tag_name": "v99.0.0", "prerelease": false, "draft": false, "html_url": "https://x/99",
  "body": "### Added\r\n- Big\r\n\r\n---\r\n\r\n**Download** the file for your computer below"},
 {"tag_name": "v100.0.0", "prerelease": false, "draft": true},
 {"tag_name": "v0.0.1", "prerelease": false, "draft": false}]"####;

fn build(version: &str, tag: Option<&str>) -> Build {
    Build { version: version.into(), tag: tag.map(Into::into), ..Build::default() }
}

pub(crate) struct T {
    pub(crate) s: Service,
    pub(crate) dir: PathBuf,
}
impl Drop for T {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

pub(crate) fn service(change: impl FnOnce(&mut Options)) -> T {
    static N: AtomicU32 = AtomicU32::new(0);
    let dir = std::env::temp_dir().join(format!("geas-service-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let mut o = Options::new(dir.clone(), PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../ui"), build(env!("CARGO_PKG_VERSION"), None));
    o.token = Some("secret".into());
    o.fetch = Arc::new(|| Ok(RELEASES.into()));
    o.probe = Arc::new(|host, _| if host.contains("0000") { json!({ "ok": false, "why": "No answer" }) } else { json!({ "ok": true, "url": format!("http://{host}:8000/") }) });
    o.ssh = "geas-test-has-no-ssh".into();
    change(&mut o);
    T { s: start(o).unwrap(), dir }
}

impl T {
    pub(crate) fn raw(&self, method: &str, path: &str, body: &str, extra: &str) -> (u16, String) {
        let port = self.s.port();
        let host = if extra.contains("Host:") { String::new() } else { format!("Host: 127.0.0.1:{port}\r\n") };
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        c.write_all(format!("{method} {path} HTTP/1.0\r\n{host}{extra}Content-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
        let mut t = String::new();
        c.read_to_string(&mut t).unwrap();
        let (head, body) = t.split_once("\r\n\r\n").unwrap();
        (head.split(' ').nth(1).unwrap().parse().unwrap(), body.to_string())
    }
    pub(crate) fn call(&self, method: &str, path: &str, body: Value) -> (u16, Value) {
        let (code, t) = self.raw(method, path, &if body.is_null() { String::new() } else { body.to_string() }, "");
        (code, serde_json::from_str(&t).unwrap_or(Value::Null))
    }
    pub(crate) fn get(&self, path: &str) -> Value {
        let (code, v) = self.call("GET", path, Value::Null);
        assert_eq!(code, 200, "{path}: {v}");
        v
    }
    fn logged(&self, what: &str) -> bool {
        self.get("/api/logs")["items"].as_array().unwrap().iter().any(|i| i["message"].as_str().unwrap().contains(what))
    }
}

#[test]
fn about_shows_version_build_and_whats_new() {
    let t = service(|_| ());
    let a = t.get("/api/about");
    assert_eq!((&a["version"], &a["channel"]), (&json!(env!("CARGO_PKG_VERSION")), &json!("development")));
    assert!(a["whats_new"].as_str().unwrap().contains("###"), "{a}");
    assert_eq!(a["settings"]["check_updates"], true);
}

#[test]
fn an_update_check_finds_the_newest_release() {
    let t = service(|_| ());
    let (_, r) = t.call("POST", "/api/updates/check", Value::Null);
    let u = &r["update"];
    // The release beats its own beta, drafts are skipped, download instructions are cut off.
    assert_eq!((&u["available"], &u["latest"]["version"], &u["error"]), (&json!(true), &json!("99.0.0"), &Value::Null));
    assert_eq!(u["latest"]["notes"], "### Added\n- Big");
    assert_eq!(t.get("/api/updates")["update"]["latest"]["tag"], "v99.0.0");
    assert!(t.logged("99.0.0 is available"));
}

#[test]
fn an_update_check_that_cannot_reach_github_says_so() {
    for answer in [Err("no network".to_string()), Ok("<html>".into())] {
        let t = service(|o| o.fetch = Arc::new(move || answer.clone()));
        let (code, r) = t.call("POST", "/api/updates/check", Value::Null);
        assert_eq!((code, &r["update"]["available"]), (200, &json!(false)));
        assert!(r["update"]["error"].as_str().unwrap().contains("Couldn't reach GitHub"));
    }
}

#[test]
fn update_checks_can_be_turned_off_and_stay_off() {
    let asked = Arc::new(AtomicU32::new(0));
    let t = service(|_| ());
    assert_eq!(t.call("PATCH", "/api/settings", json!({ "check_updates": false })).1["check_updates"], false);
    assert_eq!(t.call("PATCH", "/api/settings", json!({ "check_updates": "yes" })).0, 400);
    assert_eq!(t.call("PATCH", "/api/settings", json!({ "other": true })).0, 400);
    assert_eq!(t.raw("PATCH", "/api/settings", r#"{"check_updates": true}"#, "Origin: http://evil.example\r\n").0, 403);
    // The next start reads the file and does not ask GitHub.
    let (dir, n) = (t.dir.clone(), asked.clone());
    let again = service(move |o| {
        o.data = dir;
        o.fetch = Arc::new(move || {
            n.fetch_add(1, Ordering::Relaxed);
            Ok("[]".into())
        });
    });
    assert_eq!(again.get("/api/settings")["check_updates"], false);
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(asked.load(Ordering::Relaxed), 0);
}

#[test]
fn health_the_page_and_its_files() {
    let t = service(|_| ());
    assert_eq!(t.get("/api/health")["service"], "armature-studio");
    assert!(t.raw("GET", "/", "", "").1.contains("<title>Geas</title>"));
    for (path, code) in [("/app.js", 200), ("/styles.css", 200), ("/nope.js", 404), ("/../service/Cargo.toml", 404), ("/%2e%2e/service/Cargo.toml", 404), ("/vendor", 404)] {
        let got = t.raw("GET", path, "", "").0;
        assert!(got == code || (code == 404 && (300..500).contains(&got)), "{path}: {got}");
        assert!(!t.raw("GET", path, "", "").1.contains("geas-service"), "{path}");
    }
}

#[test]
fn commands_only_come_from_geas_itself() {
    let t = service(|_| ());
    let stop = r#"{"source": "duck window", "duck": [{"id": "d1", "ok": true}]}"#;
    let from = |origin: &str, token: &str| {
        let token = if token.is_empty() { String::new() } else { format!("X-Armature-Token: {token}\r\n") };
        t.raw("POST", "/api/estop", stop, &format!("Origin: {origin}\r\n{token}")).0
    };
    assert_eq!(from("https://evil.example", ""), 403);
    assert_eq!(from("null", ""), 403);
    assert_eq!(from("http://x:8000", "nope"), 403);
    assert_eq!(from(&format!("http://127.0.0.1:{}.evil.example", t.s.port()), ""), 403);
    assert_eq!(t.s.estop()["latched"], false);
    assert_eq!(from("http://duck-c4ef.local:8000", "secret"), 200);
    assert_eq!(t.s.estop()["latched"], true);
    assert_eq!(from(&format!("http://localhost:{}", t.s.port()), ""), 200);
    // Without a token of its own, the service accepts none.
    let t = service(|o| o.token = None);
    assert_eq!(t.raw("POST", "/api/estop", "{}", "Origin: http://x\r\nX-Armature-Token: \r\n").0, 403);
}

#[test]
fn other_computers_watch_only() {
    let t = service(|_| ());
    let (peer, mut h) = ("192.168.1.9:5000".parse().unwrap(), HeaderMap::new());
    h.insert("host", format!("127.0.0.1:{}", t.s.port()).parse().unwrap());
    h.insert("x-armature-token", "secret".parse().unwrap());
    let why = |m: Method, p: &str| refuse(&t.s.0, peer, &m, &p.parse().unwrap(), &h).map(|r| r.0);
    assert_eq!(why(Method::POST, "/api/estop"), Some(StatusCode::FORBIDDEN));
    assert_eq!(why(Method::DELETE, "/api/ducks/x"), Some(StatusCode::FORBIDDEN));
    assert_eq!(why(Method::GET, "/api/devices"), None);
}

#[test]
fn a_wrong_host_is_refused() {
    let t = service(|_| ());
    let port = t.s.port();
    let host = |h: &str| t.raw("GET", "/api/health", "", &format!("Host: {h}\r\n")).0;
    assert_eq!(host(&format!("attacker.example:{port}")), 421);
    assert_eq!(host("127.0.0.1:1"), 421);
    assert_eq!(host(&format!("localhost:{port}")), 200);
}

#[test]
fn stop_all_latches_records_every_device_and_resets() {
    let t = service(|_| ());
    let (_, st) = t.call("POST", "/api/estop", json!({ "source": "Esc", "duck": [{ "id": "d1", "name": "Duck", "ok": true, "result": "E-STOP sent" }],
        "arms": [{ "id": "a", "name": "Amber", "ok": false, "result": "bus gone" }, 7] }));
    assert_eq!((&st["latched"], &st["source"], st["results"].as_array().unwrap().len()), (&json!(true), &json!("Esc"), 2));
    assert_eq!((&st["results"][0]["name"], &st["results"][1]["ok"]), (&json!("Duck"), &json!(false)));
    let logs = t.get("/api/logs");
    let line = logs["items"].as_array().unwrap().iter().find(|i| i["source"] == "estop").unwrap();
    assert_eq!((&line["message"], &line["level"]), (&json!("Stop all from Esc: Duck E-STOP sent, Amber bus gone"), &json!("error")));
    // A stop with nothing connected does not lift a latch that is on.
    assert_eq!(t.call("POST", "/api/estop", json!({ "source": "Esc" })).1["latched"], true);
    let (_, st) = t.call("POST", "/api/estop/reset", json!({}));
    assert_eq!((&st["latched"], &st["results"]), (&json!(false), &json!([])));
}

#[test]
fn a_stop_that_cannot_be_read_is_still_a_stop() {
    let t = service(|_| ());
    assert_eq!(t.raw("POST", "/api/estop", "{broken", "").0, 200);
    assert!(t.logged("nothing to stop"));
}

#[test]
fn nothing_connected_does_not_latch() {
    let t = service(|_| ());
    let (_, st) = t.call("POST", "/api/estop", json!({ "source": "Esc" }));
    assert_eq!((&st["latched"], &st["nothing"]), (&json!(false), &json!(true)));
    assert!(t.logged("nothing to stop"));
}

#[test]
fn stopping_works_after_a_panic_and_without_a_log_file() {
    // No release to report, so nothing writes to the log while its folder is deleted.
    let t = service(|o| o.fetch = Arc::new(|| Ok("[]".into())));
    let s = t.s.clone();
    let _ = std::thread::spawn(move || {
        let _a = s.0.estop.lock().unwrap();
        let _b = s.0.log.lock().unwrap();
        panic!("on purpose");
    })
    .join();
    std::fs::remove_dir_all(&t.dir).unwrap();
    assert_eq!(t.s.stop_all("Esc", &[json!({ "id": "a", "ok": true, "result": "stopped" })])["latched"], true);
    assert_eq!(t.get("/api/estop")["latched"], true);
}

#[test]
fn ducks_are_added_renamed_and_removed() {
    let t = service(|_| ());
    let d = t.call("POST", "/api/ducks", json!({ "host": " Duck-C4EF.local ", "nickname": "Quackers" })).1["duck"].clone();
    assert_eq!((&d["host"], &d["nickname"]), (&json!("duck-c4ef.local"), &json!("Quackers")));
    assert_eq!(t.call("POST", "/api/ducks", json!({ "host": "duck-c4ef.local" })).1["duck"]["id"], d["id"]); // same address, same duck
    let path = format!("/api/ducks/{}", d["id"].as_str().unwrap());
    assert_eq!(t.call("PATCH", &path, json!({ "nickname": "Daisy" })).1["duck"]["nickname"], "Daisy");
    assert_eq!(t.call("PATCH", &path, json!({ "nickname": "  " })).1["duck"]["nickname"], "Daisy");
    let saved: Value = serde_json::from_slice(&std::fs::read(t.dir.join("ducks.json")).unwrap()).unwrap();
    assert_eq!(saved["ducks"][0]["nickname"], "Daisy");
    assert_eq!(t.get(&format!("{path}/status"))["probe"]["ok"], true);
    assert_eq!(t.call("DELETE", &path, Value::Null).1["ok"], true);
    assert_eq!(t.call("DELETE", &path, Value::Null).1["ok"], false);
    assert_eq!(t.get("/api/devices")["ducks"], json!([]));
    assert_eq!(t.call("PATCH", &path, json!({})).0, 404);
    assert_eq!(t.call("GET", &format!("{path}/status"), Value::Null).0, 404);
}

#[test]
fn bad_and_silent_addresses_are_not_added() {
    let t = service(|_| ());
    assert_eq!(t.call("POST", "/api/ducks", json!({ "host": "rm -rf /" })).0, 400);
    assert_eq!(t.call("POST", "/api/ducks", json!({ "host": "rm -rf /", "force": true })).0, 400);
    assert_eq!(t.call("POST", "/api/ducks", json!({ "host": "duck-0000.local" })).0, 400);
    assert_eq!(t.call("POST", "/api/ducks", json!([1])).0, 400);
    assert_eq!(t.get("/api/devices")["ducks"], json!([]));
    assert_eq!(t.call("POST", "/api/ducks", json!({ "host": "duck-0000.local", "force": true })).0, 200);
}

/// The real probe, against a stand-in duck on this computer.
#[test]
fn a_duck_is_recognised_by_its_studio() {
    let Ok(l) = TcpListener::bind(("127.0.0.1", ducks::PORT)) else {
        eprintln!("skipped: port {} is in use on this computer", ducks::PORT);
        return;
    };
    let answers = [
        ("200 OK", r#"{"csrf": "x", "duck": "duck-c4ef", "version": "2.2.0", "authenticated": true}"#),
        ("200 OK", "<html>a printer</html>"),
        ("302 Found\r\nLocation: http://127.0.0.1:1/", ""),
    ];
    let h = std::thread::spawn(move || {
        for (status, body) in answers {
            let (mut c, _) = l.accept().unwrap();
            let mut b = [0u8; 2048];
            let n = c.read(&mut b).unwrap();
            assert!(b[..n].starts_with(b"GET /api/session "));
            c.write_all(format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
        }
    });
    let ask = || ducks::probe("127.0.0.1", Duration::from_secs(3));
    let p = ask();
    assert_eq!((&p["ok"], &p["duck"], &p["version"], &p["signed_in"]), (&json!(true), &json!("duck-c4ef"), &json!("2.2.0"), &json!(true)));
    assert!(ask()["why"].as_str().unwrap().contains("not as Armature Studio"));
    assert_eq!(ask()["ok"], false);
    h.join().unwrap();
    assert!(ask()["why"].as_str().unwrap().contains("No answer from"));
    assert!(ducks::probe("no-such-duck.invalid", Duration::from_secs(5))["ok"] == false);
}

#[test]
fn a_slow_address_does_not_hold_anyone_up() {
    let t = service(|o| o.probe = Arc::new(|_, _| {
        std::thread::sleep(Duration::from_secs(8));
        json!({ "ok": true })
    }));
    let t0 = Instant::now();
    let (_, p) = t.call("POST", "/api/ducks/probe", json!({ "host": "duck-c4ef.local" }));
    assert_eq!(p["why"], "duck-c4ef.local did not answer within 3 s");
    assert!(t0.elapsed() < Duration::from_secs(5));
}

#[test]
fn the_event_stream() {
    let t = service(|_| ());
    let (mut ws, _) = tungstenite::connect(format!("ws://127.0.0.1:{}/ws/events", t.s.port())).unwrap();
    let mut next = || loop {
        if let tungstenite::Message::Text(x) = ws.read().unwrap() {
            return serde_json::from_str::<Value>(&x).unwrap();
        }
    };
    assert_eq!(next()["type"], "hello");
    t.call("POST", "/api/estop", json!({ "source": "button" }));
    let mut seen = std::collections::BTreeSet::new();
    while !(seen.contains("estop") && seen.contains("log")) {
        seen.insert(next()["type"].as_str().unwrap().to_string());
    }
}

#[test]
fn logs_since_and_the_file() {
    let t = service(|_| ());
    let (_, r) = t.call("POST", "/api/logs", json!({ "message": "é".repeat(3000), "level": "loud", "device": "Duck", "source": "stop" }));
    let i = &r["item"];
    assert_eq!((i["message"].as_str().unwrap().chars().count(), &i["level"], &i["device"]), (2000, &json!("info"), &json!("Duck")));
    let seq = i["seq"].as_u64().unwrap();
    assert_eq!(t.get(&format!("/api/logs?since={}", seq - 1))["items"].as_array().unwrap()[0]["seq"], seq);
    let file = std::fs::read_to_string(t.dir.join("studio-log.jsonl")).unwrap();
    assert!(file.lines().all(|l| serde_json::from_str::<Value>(l).is_ok_and(|v| v["seq"].is_u64())));
}

#[test]
fn versions_sort_by_the_rules() {
    let order = ["0.2.0", "0.2.1", "0.3.0-alpha", "0.3.0-alpha.1", "0.3.0-alpha.beta", "0.3.0-beta.2", "0.3.0-beta.11", "0.3.0-rc.1", "0.3.0", "1.0.0"];
    for w in order.windows(2) {
        assert!(version::newer(w[1], w[0]) && !version::newer(w[0], w[1]), "{} > {}", w[1], w[0]);
    }
    assert!(!version::newer("0.3.0", "0.3.0") && !version::newer("junk", "0.1.0") && !version::newer("1.0", "0.1.0"));
}

#[test]
fn release_builds_ignore_pre_releases() {
    assert_eq!(build("1.0.0", Some("v1.0.0")).channel(), "release");
    assert_eq!(build("1.0.0-beta.1", Some("v1.0.0-beta.1")).channel(), "pre-release");
    assert_eq!(build("1.0.0", None).channel(), "development");
    let all: Value = serde_json::from_str(RELEASES).unwrap();
    let only = json!([all[0], all[3]]);
    assert_eq!(build("1.0.0", Some("v1.0.0")).latest(&only).unwrap()["version"], "0.0.1");
    assert_eq!(build("1.0.0", None).latest(&only).unwrap()["version"], "99.0.0-beta.1");
}
