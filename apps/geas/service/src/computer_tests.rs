// SPDX-License-Identifier: Apache-2.0
//! The check of a duck's own computer: counting, verdicts, and whole checks against a stand-in duck.

use super::*;
use crate::tests::{service, T};
use std::io::{Read, Write};
use std::net::TcpListener;
use tokio_tungstenite::tungstenite;

struct Rows {
    n: usize,
    hz: f64,
    late: i64,
    c: Option<f64>,
    slowed: Option<bool>,
    posture: &'static str,
}
impl Default for Rows {
    fn default() -> Self {
        Self { n: 181, hz: 50.0, late: 0, c: Some(50.0), slowed: Some(false), posture: "walking" }
    }
}

/// A reading every 2 s.
fn rows(r: Rows) -> Vec<Sample> {
    (0..r.n)
        .map(|i| Sample { t: i as f64 * 2.0, hz: r.hz, target: 50.0, missed: 7 + i as i64 * r.late, c: r.c, slowed: r.slowed, posture: Some(r.posture.into()) })
        .collect()
}

fn level(s: &[Sample]) -> &'static str {
    verdict(summarise(s).as_ref()).level
}

#[test]
fn late_steps_are_counted_from_the_start_of_the_check() {
    let s = summarise(&rows(Rows { late: 3, ..Rows::default() })).unwrap();
    assert_eq!((s.late, s.steps, s.seconds), (540, 18000, 360.0));
    assert_eq!(s.late_by_minute.iter().sum::<i64>(), 540);
}

#[test]
fn a_restart_is_not_a_negative_count() {
    let mut a = rows(Rows { n: 20, late: 5, ..Rows::default() });
    a.extend(rows(Rows { n: 20, ..Rows::default() }).into_iter().map(|x| Sample { t: x.t + 40.0, missed: 0, ..x }));
    let s = summarise(&a).unwrap();
    assert_eq!((s.late, s.restarts), (95, 1));
}

#[test]
fn time_nobody_watched_is_left_out() {
    let mut a = rows(Rows { n: 20, ..Rows::default() });
    a.extend(rows(Rows { n: 20, ..Rows::default() }).into_iter().map(|x| Sample { t: x.t + 100.0, ..x }));
    let s = summarise(&a).unwrap();
    assert_eq!((s.seconds, s.gaps_s), (76.0, 62.0));
}

#[test]
fn old_or_missing_numbers_are_no_reading() {
    let good = json!({ "t": "state", "health_age_ms": 900, "posture": "holding", "loop": { "hz": 50, "target": 50, "missed": 2 }, "cpu": { "c": null, "throttled": null } });
    assert_eq!(sample(&good, 1.0).unwrap().missed, 2);
    for (k, v) in [
        ("health_age_ms", json!(60_000)),
        ("health_age_ms", json!(null)),
        ("loop", json!({})),
        ("loop", json!(7)),
        ("t", json!("pad")),
        ("loop", json!({ "hz": null, "target": 50, "missed": 2 })),
        ("loop", json!({ "hz": true, "target": 50, "missed": 2 })),
        ("loop", json!({ "hz": 50, "target": 0, "missed": 2 })),
        ("loop", json!({ "hz": 50, "target": 50, "missed": -1 })),
    ] {
        let mut bad = good.clone();
        bad[k] = v;
        assert!(sample(&bad, 1.0).is_none(), "{bad}");
    }
    assert!(sample(&json!([]), 1.0).is_none());
}

#[test]
fn verdicts() {
    let is = |want: &str, r: Rows| assert_eq!(level(&rows(r)), want);
    is("keeps_up", Rows::default());
    is("keeps_up", Rows { posture: "policy", ..Rows::default() }); // standing, but its policy runs
    is("no_policy", Rows { posture: "holding", ..Rows::default() });
    is("unknown", Rows { n: 5, ..Rows::default() });
    is("so_far", Rows { n: 31, ..Rows::default() }); // a minute says little about heat
    is("unknown", Rows { n: 0, ..Rows::default() });
    is("too_slow", Rows { hz: 43.9, ..Rows::default() });
    is("too_slow", Rows { late: 2, ..Rows::default() }); // 2% late
    is("too_slow", Rows { slowed: Some(true), ..Rows::default() });
    is("watch", Rows { c: Some(83.0), ..Rows::default() });
    is("keeps_up", Rows { c: None, slowed: None, ..Rows::default() });
    let mut dip = rows(Rows::default());
    dip[10].hz = 41.0;
    assert_eq!(level(&dip), "watch");
}

#[test]
fn reasons_are_in_plain_words() {
    let why = |r: Rows| verdict(summarise(&rows(r)).as_ref()).why;
    assert_eq!(why(Rows { hz: 43.9, ..Rows::default() }), ["It makes 43.9 steps a second instead of 50."]);
    let mut few = rows(Rows::default());
    few.last_mut().unwrap().missed += 30;
    assert_eq!(verdict(summarise(&few).as_ref()).why, ["30 of 18,000 steps took longer than their time slot."]);
}

/// A duck's Studio, as far as a check needs one. Ends with its first stream; `hang_up` ends that after a moment.
struct Duck {
    port: u16,
    heard: Arc<Mutex<Vec<String>>>,
    origin: Arc<Mutex<Option<(String, String)>>>,
}

fn duck(status: &'static str, hang_up: bool) -> Duck {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let d = Duck { port: l.local_addr().unwrap().port(), heard: Arc::default(), origin: Arc::default() };
    let (heard, origin) = (d.heard.clone(), d.origin.clone());
    std::thread::spawn(move || {
        let (mut c, _) = l.accept().unwrap();
        let mut b = [0u8; 2048];
        let n = c.read(&mut b).unwrap();
        assert!(b[..n].starts_with(b"GET /api/session "));
        c.write_all(format!("HTTP/1.1 {status}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}").as_bytes()).unwrap();
        drop(c);
        let Ok((c, _)) = l.accept() else { return };
        #[allow(clippy::result_large_err)]
        let see = |q: &tungstenite::handshake::server::Request, r| {
            let h = |k: &str| q.headers().get(k).map_or(String::new(), |v| v.to_str().unwrap().into());
            *origin.lock().unwrap() = Some((h("origin"), h("host")));
            Ok(r)
        };
        let mut ws = tungstenite::accept_hdr(c, see).unwrap();
        ws.get_ref().set_read_timeout(Some(Duration::from_millis(20))).unwrap();
        let state = json!({ "t": "state", "health_age_ms": 100, "posture": "walking",
            "loop": { "hz": 50.0, "target": 50.0, "missed": 4 }, "cpu": { "c": 48.5, "throttled": false } });
        for i in 0..400 {
            if (hang_up && i == 5) || ws.send(Message::text(state.to_string())).is_err() {
                return;
            }
            match ws.read() {
                Ok(Message::Text(t)) => heard.lock().unwrap().push(t.to_string()),
                Err(tungstenite::Error::Io(e)) if [std::io::ErrorKind::WouldBlock, std::io::ErrorKind::TimedOut].contains(&e.kind()) => {}
                Err(_) => return,
                Ok(_) => {}
            }
        }
    });
    d
}

const CHECK: &str = "/api/ducks/d1/computer/check";

fn with_duck(port: u16) -> T {
    service(|o| {
        o.duck_port = port;
        std::fs::create_dir_all(&o.data).unwrap();
        std::fs::write(o.data.join("ducks.json"), r#"{"ducks": [{"id": "d1", "host": "127.0.0.1", "nickname": "Daisy"}]}"#).unwrap();
    })
}

fn wait_until_over(t: &T) -> Value {
    for _ in 0..200 {
        let v = t.get("/api/ducks/d1/computer");
        if v["running"].is_null() {
            return v;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("the check did not end");
}

#[test]
fn a_check_sends_only_heartbeats_and_keeps_the_result() {
    let d = duck("200 OK", false);
    let t = with_duck(d.port);
    assert_eq!(t.get("/api/ducks/d1/computer")["last"], Value::Null);
    assert_eq!(t.call("POST", CHECK, json!({ "minutes": 1 })).0, 200);
    assert_eq!(t.call("POST", CHECK, json!({ "minutes": 1 })).0, 409);
    std::thread::sleep(Duration::from_millis(2500));
    let v = t.get("/api/ducks/d1/computer");
    assert!(v["running"]["samples"].as_array().unwrap().len() >= 2, "{v}");
    assert!(v["running"]["elapsed"].as_f64().unwrap() >= 2.0);
    assert_eq!(t.call("POST", "/api/ducks/d1/computer/stop", json!({})).1["ok"], true);
    let v = t.get("/api/ducks/d1/computer");
    assert_eq!(v["running"], Value::Null);
    assert_eq!((&v["last"]["summary"]["max_c"], &v["last"]["stopped"]), (&json!(48.5), &json!("Stopped before the end.")));
    assert_eq!(v["last"]["verdict"]["level"], "unknown"); // 2 s say nothing
    let heard = d.heard.lock().unwrap();
    assert!(!heard.is_empty() && heard.iter().all(|m| serde_json::from_str::<Value>(m).unwrap()["t"] == "hb"), "{heard:?}");
    let (origin, host) = d.origin.lock().unwrap().clone().unwrap();
    assert_eq!(origin, format!("http://{host}"));
    assert_eq!(t.call("POST", "/api/ducks/d1/computer/stop", json!({})).1["ok"], false);
    // A duck that is removed takes its result along.
    assert!(t.dir.join("duck-checks/d1.json").is_file());
    assert_eq!(t.call("DELETE", "/api/ducks/d1", Value::Null).1["ok"], true);
    assert!(!t.dir.join("duck-checks/d1.json").exists());
}

#[test]
fn removing_a_duck_ends_its_check() {
    let t = with_duck(duck("200 OK", false).port);
    t.call("POST", CHECK, json!({ "minutes": 1 }));
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(t.call("DELETE", "/api/ducks/d1", Value::Null).1["ok"], true);
    assert!(lock(&t.s.0.checks.running).is_empty());
    assert!(!t.dir.join("duck-checks/d1.json").exists());
}

#[test]
fn a_password_is_said_plainly_and_keeps_the_last_result() {
    let t = with_duck(duck("401 Unauthorized", false).port);
    std::fs::create_dir_all(t.dir.join("duck-checks")).unwrap();
    std::fs::write(t.dir.join("duck-checks/d1.json"), r#"{"summary": {"hz": 50}, "at": 1}"#).unwrap();
    t.call("POST", CHECK, json!({ "minutes": 1 }));
    let last = wait_until_over(&t)["last"].clone();
    assert_eq!(last["summary"], json!({ "hz": 50 }));
    assert!(last["failed_since"].as_str().unwrap().contains("password"));
}

#[test]
fn a_duck_that_hangs_up_or_does_not_answer() {
    let t = with_duck(duck("200 OK", true).port);
    t.call("POST", CHECK, json!({}));
    assert_eq!(wait_until_over(&t)["last"]["stopped"], "The duck closed the connection.");
    // Nobody at that port, and a check can be started again.
    let free = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let t = with_duck(free);
    for _ in 0..2 {
        assert_eq!(t.call("POST", CHECK, json!({})).0, 200);
        assert_eq!(wait_until_over(&t)["last"]["stopped"], "Can't reach 127.0.0.1.");
    }
}

#[test]
fn who_may_start_one_and_for_how_long() {
    let t = with_duck(1);
    for minutes in [json!(0), json!(31), json!("x"), json!(null), json!(true)] {
        assert_eq!(t.call("POST", CHECK, json!({ "minutes": minutes })).0, 409, "{minutes}");
    }
    assert_eq!(t.raw("POST", CHECK, r#"{"minutes": 1}"#, "Origin: http://evil.example\r\n").0, 403);
    assert_eq!(t.call("GET", "/api/ducks/nope/computer", Value::Null).0, 404);
    assert_eq!(t.call("POST", "/api/ducks/nope/computer/check", json!({})).0, 404);
}

/// A look before the first walk: the same stream, the same heartbeats, and no more.
#[test]
fn a_look_sends_only_heartbeats_and_says_what_is_missing() {
    let d = duck("200 OK", false);
    let t = with_duck(d.port);
    let r = t.get("/api/ducks/d1/ready");
    let lines = r["ready"]["lines"].as_array().unwrap();
    assert_eq!((&r["ready"]["ok"], lines.len()), (&json!(false), 4), "{r}");
    assert!(lines[1..].iter().all(|l| l["level"] == "unknown"), "nothing is guessed: {r}");
    assert!(d.heard.lock().unwrap().iter().all(|m| m.contains(r#""t":"hb""#)));
    assert_eq!(t.call("GET", "/api/ducks/nobody/ready", Value::Null).0, 404);
    let t = with_duck(1);
    let (code, r) = t.call("GET", "/api/ducks/d1/ready", Value::Null);
    assert_eq!((code, r["error"].as_str().unwrap()), (502, "Can't reach 127.0.0.1."));
}
