// SPDX-License-Identifier: Apache-2.0
//! Against a stand-in for the duck's Studio: what it is sent, and what Geas makes of its answers.

use super::*;
use crate::tests::{service, T};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
#[cfg(unix)]
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
use tokio_tungstenite::tungstenite;

#[derive(Default)]
struct Duck {
    port: u16,
    /// Commands in the order they came, with the connection they came on.
    got: Mutex<Vec<(u32, Value)>>,
    relaxed: AtomicBool,
    /// Takes an E-STOP but its servos never let go.
    stuck: AtomicBool,
    /// The first connection hangs: it takes nothing and sends nothing more.
    hang: AtomicBool,
    hung: AtomicBool,
    password: bool,
    /// Takes "walk"; otherwise it refuses it.
    walks: bool,
    conns: AtomicU32,
    largest: AtomicU32,
}

fn studio(d: Duck) -> Arc<Duck> {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let d = Arc::new(Duck { port: l.local_addr().unwrap().port(), ..d });
    let me = d.clone();
    std::thread::spawn(move || {
        for c in l.incoming() {
            let (c, d) = (c.unwrap(), me.clone());
            std::thread::spawn(move || d.serve(c));
        }
    });
    d
}

impl Duck {
    #[allow(clippy::result_large_err)]
    fn serve(&self, mut c: TcpStream) {
        let mut b = [0u8; 4096];
        let n = c.peek(&mut b).unwrap_or(0);
        let head = String::from_utf8_lossy(&b[..n]).to_lowercase();
        let signed_in = !self.password || head.contains("cookie: studio_session=ok");
        if !head.starts_with("get /ws ") {
            return self.web(&mut c, signed_in);
        }
        assert!(head.contains(&format!("origin: http://127.0.0.1:{}", self.port)), "{head}");
        let mut ws = tungstenite::accept(c).unwrap();
        let conn = self.conns.fetch_add(1, SeqCst) + 1;
        ws.get_ref().set_read_timeout(Some(Duration::from_millis(20))).unwrap();
        loop {
            if conn == 1 && self.hang.load(SeqCst) {
                self.hung.store(true, SeqCst);
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
            match ws.read() {
                Ok(Message::Text(t)) => {
                    let v: Value = serde_json::from_str(&t).unwrap();
                    if v["t"] == "cmd" {
                        if v["name"] == "relax" {
                            self.relaxed.store(!self.stuck.load(SeqCst), SeqCst);
                        }
                        self.got.lock().unwrap().push((conn, v.clone()));
                        let refuse = v["args"]["op"] == "walk" && !self.walks;
                        let r = json!({ "t": "result", "id": v["id"], "ok": !refuse, "reason": if refuse { "Torque off: click 'Stand Up' first" } else { "" }, "data": {} });
                        ws.send(Message::text(r.to_string())).unwrap();
                    }
                }
                Err(tungstenite::Error::Io(e)) if [std::io::ErrorKind::WouldBlock, std::io::ErrorKind::TimedOut].contains(&e.kind()) => {}
                Err(_) => return,
                Ok(_) => {}
            }
            let state = if self.relaxed.load(SeqCst) { "confirmed" } else { "ready" };
            let s = json!({ "t": "state", "posture": "holding", "robotd_ok": true, "estop": { "state": state, "why": "" } });
            if ws.send(Message::text(s.to_string())).is_err() {
                return;
            }
        }
    }

    fn web(&self, c: &mut TcpStream, signed_in: bool) {
        let (mut all, mut b) = (Vec::new(), [0u8; 65536]);
        let (head, body) = loop {
            let n = c.read(&mut b).unwrap_or(0);
            all.extend_from_slice(&b[..n]);
            let Some(at) = all.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
            let head = String::from_utf8_lossy(&all[..at]).to_lowercase();
            let long: usize = head.lines().find_map(|l| l.strip_prefix("content-length: ")).map_or(0, |n| n.parse().unwrap());
            if all.len() >= at + 4 + long || n == 0 {
                break (head, all[at + 4..].to_vec());
            }
        };
        self.largest.fetch_max(body.len() as u32, SeqCst);
        let (status, extra, answer) = if head.starts_with("post /api/login ") {
            if serde_json::from_slice::<Value>(&body).unwrap()["password"] == "quack" {
                ("200 OK", "Set-Cookie: studio_session=ok; HttpOnly; Path=/\r\n", json!({ "ok": true }))
            } else {
                ("401 Unauthorized", "", json!({ "ok": false, "error": "Incorrect password" }))
            }
        } else if !signed_in {
            ("401 Unauthorized", "", json!({ "ok": false, "has_password": true }))
        } else if head.starts_with("get /api/session ") {
            ("200 OK", "", json!({ "ok": true, "csrf": "word" }))
        } else {
            assert!(head.contains("x-csrf: word"), "{head}");
            if head.contains("/api/models/op ") {
                ("400 Bad Request", "", json!({ "ok": false, "error": "Model HOME pose differs from boot control contract; redeploy and restart robotd" }))
            } else {
                ("200 OK", "", json!({ "ok": true, "data": {
                    "slots": [{ "slot": "walk", "path": "/a" }, { "slot": "sitstand", "path": "/c" }],
                    "items": [{ "id": "1", "name": "Card", "source": "builtin", "suggested_slot": "walk", "path": "/a", "installed": true },
                              { "id": "2", "name": "New", "source": "imported", "suggested_slot": "walk", "path": "/b", "installed": true },
                              { "id": "3", "name": "Sit", "source": "builtin", "suggested_slot": "sitstand", "path": "/c", "installed": true }],
                    "capabilities": { "select": false, "reason": "Release torque", "import": true } } }))
            }
        };
        let t = answer.to_string();
        let _ = c.write_all(format!("HTTP/1.1 {status}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{t}", t.len()).as_bytes());
    }

    fn ops(&self) -> Vec<String> {
        self.got.lock().unwrap().iter().map(|(_, v)| v["args"]["op"].as_str().or(v["name"].as_str()).unwrap().to_string()).filter(|o| o != "watch").collect()
    }
}

/// Stands in for ssh and the guard on the duck: agrees to everything but "sit", and says what it would see. It keeps what
/// it was asked in a file.
#[cfg(unix)]
const GUARD: &str = r#"#!/bin/sh
read -r code
phase=standing
say() { echo "{\"t\":\"state\",\"phase\":\"$phase\",\"torque\":false,\"where\":\"straight\",\"walk\":{\"straight\":true},\"no\":{}}"; }
while read -r l; do
  case "$l" in
    *hb*) ;;
    *) echo "$l" >> "$0.asked"; id=${l#*\"id\":}; id=${id%%[,\}]*}; ok=true
      case "$l" in *'"kind":"walk"'*) phase=walk;; *'"kind":"sit"'*) ok=false;; *'"do":"ease"'*) phase=standing;; *'"do":"off"'*) phase=off;; esac
      say; echo "{\"t\":\"answer\",\"id\":$id,\"ok\":$ok,\"why\":\"Sitting is not safe with it\"}";;
  esac
  say
done
"#;

#[cfg(unix)]
fn guarded(d: &Duck) -> (T, impl Fn() -> Vec<String>) {
    use std::os::unix::fs::PermissionsExt;
    let mut file = PathBuf::new();
    let t = geas_with(d, |o| {
        file = o.data.join("ssh");
        std::fs::write(&file, GUARD).unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o755)).unwrap();
        o.ssh = file.clone();
    });
    until("the guard", || t.get("/api/ducks/d1/live")["live"]["guard"]["on"] == true);
    (t, move || std::fs::read_to_string(file.with_extension("asked")).unwrap_or_default().lines().map(Into::into).collect())
}

fn geas(d: &Duck) -> T {
    geas_with(d, |_| {})
}

fn geas_with(d: &Duck, change: impl FnOnce(&mut crate::Options)) -> T {
    let port = d.port;
    let t = service(|o| {
        o.duck_port = port;
        std::fs::create_dir_all(&o.data).unwrap();
        std::fs::write(o.data.join("ducks.json"), r#"{"ducks": [{"id": "d1", "host": "127.0.0.1", "nickname": "Daisy"}]}"#).unwrap();
        change(o);
    });
    assert_eq!(t.call("POST", "/api/ducks/d1/link", json!({})).0, 200);
    t
}

fn until(what: &str, mut f: impl FnMut() -> bool) {
    for _ in 0..300 {
        if f() {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    panic!("never: {what}");
}

fn phase(t: &T, p: &str) {
    until(p, || t.get("/api/ducks/d1/live")["live"]["phase"] == p);
}

fn on(t: &T) {
    until("a state", || t.get("/api/ducks/d1/live")["live"]["duck"]["posture"] == "holding");
}

#[test]
fn connecting_moves_nothing() {
    let d = studio(Duck::default());
    let t = geas(&d);
    on(&t);
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(d.ops(), ["drive"]); // opens the controls, which sends no movement
    assert_eq!(t.get("/api/estop")["devices"], 1);
}

#[test]
fn nothing_moves_without_the_guard() {
    let d = studio(Duck::default());
    let t = geas(&d);
    on(&t);
    until("the reason", || t.get("/api/ducks/d1/live")["live"]["guard"]["why"].as_str().unwrap().contains("could not start ssh"));
    for what in ["stand", "balance", "walk", "drive", "sit", "off"] {
        let (code, r) = t.call("POST", "/api/ducks/d1/do", json!({ "do": what, "holding": true }));
        assert!(code == 409 && r["error"].as_str().unwrap().contains("automatic stop is not running"), "{what}: {r}");
    }
    assert_eq!(t.call("POST", "/api/ducks/d1/drive", json!({ "forward": 1 })).0, 409);
    assert_eq!(d.ops(), ["drive"]);
    // Stopping still works, the duck's own way.
    assert_eq!(t.call("POST", "/api/ducks/d1/do", json!({ "do": "stop" })).0, 200);
    assert_eq!(d.ops(), ["drive", "walk_stop"]);
}

#[cfg(unix)]
#[test]
fn a_timed_walk_is_agreed_slow_and_ends() {
    let d = studio(Duck { walks: true, ..Duck::default() });
    let (t, asked) = guarded(&d);
    let go = |v: Value| t.call("POST", "/api/ducks/d1/do", v);
    assert_eq!(go(json!({ "do": "walk", "seconds": 1 })).0, 409, "nobody said that they hold it");
    assert!(asked().is_empty());
    assert_eq!(go(json!({ "do": "walk", "seconds": 1, "holding": true })).0, 200);
    let start = Instant::now();
    until("the end", || {
        t.get("/api/ducks/d1/live"); // somebody looks
        asked().last().unwrap().contains("the walk is done")
    });
    assert!((2.0..5.0).contains(&start.elapsed().as_secs_f64()), "{:?}", start.elapsed());
    assert!(asked()[0].contains(r#""do":"arm""#) && asked()[0].contains(r#""limit":4.2"#), "{}", asked()[0]);
    let got = d.got.lock().unwrap();
    let ops: Vec<&str> = got.iter().filter_map(|(_, v)| v["args"]["op"].as_str()).filter(|o| *o != "watch").collect();
    assert_eq!((ops[1], ops[2], *ops.last().unwrap()), ("walk", "sticks", "stop"));
    assert!(got.iter().filter(|(_, v)| v["args"]["op"] == "sticks").all(|(_, v)| v["args"]["ly"] == -0.25), "0.1 m/s of 0.4");
}

#[cfg(unix)]
#[test]
fn stop_ends_a_timed_walk_and_a_refusal_comes_through() {
    let d = studio(Duck { walks: true, ..Duck::default() });
    let (t, asked) = guarded(&d);
    let go = |what: &str| t.call("POST", "/api/ducks/d1/do", json!({ "do": what, "seconds": 9, "holding": true }));
    assert_eq!(go("walk").0, 200);
    until("steps", || d.ops().iter().any(|o| o == "sticks"));
    assert_eq!(go("stop").0, 200);
    until("halt", || d.ops().last().unwrap() == "stop");
    let n = d.ops().len();
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(d.ops().len(), n, "no more steps");
    assert!(asked().last().unwrap().contains("you pressed Stop"));
    assert_eq!(go("sit").1["error"], "Sitting is not safe with it");
    // An E-STOP reaches the guard as well.
    t.call("POST", "/api/ducks/d1/estop", json!({}));
    until("the third way", || asked().last().unwrap().contains("E-STOP"));
}

#[cfg(unix)]
#[test]
fn a_held_direction_repeats_and_ends_by_itself() {
    let d = studio(Duck { walks: true, ..Duck::default() });
    let (t, _) = guarded(&d);
    assert_eq!(t.call("POST", "/api/ducks/d1/drive", json!({ "forward": 1 })).0, 409, "no walk yet");
    assert_eq!(t.call("POST", "/api/ducks/d1/do", json!({ "do": "drive", "holding": true })).0, 200);
    for _ in 0..3 {
        assert_eq!(t.call("POST", "/api/ducks/d1/drive", json!({ "forward": 0.5, "turn": 9 })).0, 200);
        std::thread::sleep(Duration::from_millis(100));
    }
    // The page says nothing more. Nobody asked for a stop, and it still comes.
    until("a stop", || d.ops().last().unwrap() == "stop");
    let got = d.got.lock().unwrap();
    let sticks: Vec<&Value> = got.iter().map(|(_, v)| &v["args"]).filter(|a| a["op"] == "sticks").collect();
    assert!((3..=8).contains(&sticks.len()), "{}", sticks.len());
    // As on a gamepad: up is negative, and nothing beyond the end of the stick.
    assert_eq!((&sticks[0]["ly"], &sticks[0]["rx"]), (&json!(-0.5), &json!(-1.0)));
    let seq: Vec<i64> = got.iter().filter_map(|(_, v)| v["args"]["seq"].as_i64()).collect();
    assert!(seq.windows(2).all(|w| w[0] < w[1]), "{seq:?}");
}

#[test]
fn an_estop_counts_only_when_the_servos_confirm() {
    let d = studio(Duck::default());
    let t = geas(&d);
    on(&t);
    let (_, r) = t.call("POST", "/api/ducks/d1/estop", json!({}));
    assert!(r["ok"] == true && r["result"].as_str().unwrap().contains("all 15 servos let go"), "{r}");
    std::thread::sleep(Duration::from_millis(250));
    assert_eq!(d.ops().last().unwrap(), "relax", "nothing may follow an E-STOP by itself");

    let d = studio(Duck { stuck: true.into(), ..Duck::default() });
    let t = geas(&d);
    on(&t);
    let (_, r) = t.call("POST", "/api/ducks/d1/estop", json!({}));
    assert!(r["ok"] == false && r["result"].as_str().unwrap().contains("NOT confirmed") && r["result"].as_str().unwrap().contains("cut its power"), "{r}");
}

#[test]
fn an_estop_finds_a_second_way_when_the_connection_hangs() {
    let d = studio(Duck::default());
    let t = geas(&d);
    on(&t);
    d.hang.store(true, SeqCst);
    until("the hang", || d.hung.load(SeqCst));
    let start = Instant::now();
    let _ = t.call("POST", "/api/ducks/d1/estop", json!({}));
    let got = d.got.lock().unwrap();
    let relax = got.iter().find(|(_, v)| v["name"] == "relax").expect("the E-STOP never arrived");
    assert_eq!(relax.0, 2, "it should have come on a new connection");
    assert!(start.elapsed() < Duration::from_secs(4));
}

#[test]
fn stop_all_stops_ducks_and_keeps_them_stopped() {
    let d = studio(Duck::default());
    let t = geas(&d);
    on(&t);
    let (_, e) = t.call("POST", "/api/estop", json!({ "source": "Esc" }));
    assert_eq!((&e["latched"], &e["results"][0]["name"]), (&json!(true), &json!("Daisy")));
    until("the confirmation", || t.get("/api/estop")["results"][0]["result"].as_str().unwrap().contains("servos let go"));
    assert_eq!(t.call("POST", "/api/ducks/d1/do", json!({ "do": "stand" })).0, 409);
    assert_eq!(t.call("POST", "/api/ducks/d1/drive", json!({ "forward": 1 })).0, 409);
    assert_eq!(t.call("POST", "/api/ducks/d1/do", json!({ "do": "stop" })).0, 200);
    std::thread::sleep(Duration::from_millis(200));
    assert!(!d.ops().iter().any(|o| o == "stand" || o == "sticks"), "{:?}", d.ops());
    t.call("POST", "/api/estop/reset", json!({}));
    assert_eq!(t.call("POST", "/api/ducks/d1/do", json!({ "do": "take_over" })).0, 200);
    // A duck that is connected and also open in a window is stopped twice and shown once.
    let st = t.s.keep_stop("Esc", &[json!({ "id": "duck-d1", "name": "Daisy", "ok": true, "result": "x" })], t.s.stop_ducks());
    assert_eq!(st["results"].as_array().unwrap().len(), 1, "{st}");
}

#[cfg(unix)]
#[test]
fn the_ducks_reasons_come_through() {
    let d = studio(Duck::default());
    let (t, asked) = guarded(&d);
    let (code, r) = t.call("POST", "/api/ducks/d1/do", json!({ "do": "walk", "holding": true }));
    assert!(asked().last().unwrap().contains("the duck refused"), "the guard stands down again");
    assert_eq!((code, r["error"].as_str().unwrap()), (409, "Torque off: click 'Stand Up' first"));
    assert_eq!(t.call("POST", "/api/ducks/d1/do", json!({ "do": "reboot" })).0, 409);
    assert_eq!(t.call("POST", "/api/ducks/nope/do", json!({ "do": "stand" })).0, 409);
    assert!(t.call("DELETE", "/api/ducks/d1/link", Value::Null).1["ok"] == true);
    assert_eq!(t.call("POST", "/api/ducks/d1/do", json!({ "do": "stand" })).0, 409);
}

#[test]
fn a_password_is_passed_on_and_not_kept() {
    let d = studio(Duck { password: true, ..Duck::default() });
    let t = geas(&d);
    phase(&t, "password");
    assert_eq!(t.call("POST", "/api/ducks/d1/signin", json!({ "password": "wrong" })).1["error"], "Incorrect password");
    assert_eq!(t.call("POST", "/api/ducks/d1/signin", json!({ "password": "quack" })).0, 200);
    on(&t);
    assert_eq!(t.get("/api/ducks/d1/ready")["ok"], true); // the other reads use the sign-in too
    for f in std::fs::read_dir(&t.dir).unwrap().flatten().filter(|f| f.path().is_file()) {
        let text = std::fs::read_to_string(f.path()).unwrap();
        assert!(!text.contains("quack") && !text.contains("studio_session"), "{:?}", f.path());
    }
    assert!(!t.get("/api/ducks/d1/live").to_string().contains("word"));
}

#[test]
fn walks_are_listed_sent_and_refused_in_plain_words() {
    let d = studio(Duck::default());
    let t = geas(&d);
    on(&t);
    let w = t.get("/api/ducks/d1/walks");
    let items = w["items"].as_array().unwrap();
    assert_eq!(items.iter().map(|i| (i["name"].as_str().unwrap(), i["in_use"].as_bool().unwrap(), i["on_card"].as_bool().unwrap())).collect::<Vec<_>>(), [("Card", true, true), ("New", false, false)]);
    assert_eq!((&w["can_change"], &w["why_not"]), (&json!(false), &json!("Release torque")));
    // Larger than what Geas takes anywhere else.
    let big = "x".repeat(3 << 20);
    assert_eq!(t.raw("POST", "/api/ducks/d1/walks/import?file=walk.zip", &big, "").0, 200);
    assert_eq!(d.largest.load(SeqCst), 3 << 20);
    assert_eq!(t.raw("POST", "/api/ducks/d1/walks/import?file=walk.exe", "x", "").0, 409);
    let (_, r) = t.call("POST", "/api/ducks/d1/walks/use", json!({ "id": "2" }));
    assert!(r["error"].as_str().unwrap().starts_with("This walk stands in a different pose"), "{r}");
}

#[test]
fn other_websites_cannot_move_the_duck() {
    let d = studio(Duck::default());
    let t = geas(&d);
    on(&t);
    for path in ["do", "drive", "look-anew", "link", "signin", "walks/use", "walks/import?file=a.zip"] {
        assert_eq!(t.raw("POST", &format!("/api/ducks/d1/{path}"), r#"{"do": "stand", "forward": 1}"#, "Origin: http://evil.example\r\n").0, 403, "{path}");
    }
    assert_eq!(d.ops(), ["drive"]);
}
