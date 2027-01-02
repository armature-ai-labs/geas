// SPDX-License-Identifier: Apache-2.0
//! The guide is whole and agrees with itself, and the safety rules hold for both batteries.

use super::*;
use crate::tests::{service, T};
use std::collections::BTreeMap;

const BOTH: [&str; 2] = ["np-f550", "18650"];

fn sum(field: &str, battery: &str) -> BTreeMap<String, u64> {
    let mut n = BTreeMap::new();
    for s in steps().iter().map(|s| step_for(s, Some(battery))) {
        for x in list(&s[field]) {
            *n.entry(x["size"].as_str().unwrap().to_string()).or_default() += x["qty"].as_u64().unwrap();
        }
    }
    n
}

#[test]
fn the_steps_use_exactly_the_screws_bearings_and_servos_on_the_parts_list() {
    let qty = |end: &str| {
        let p = list(&guide()["parts"]).iter().find(|p| p["name"].as_str().unwrap().ends_with(end)).unwrap_or_else(|| panic!("no part {end}"));
        p["qty"].as_u64().unwrap()
    };
    for b in BOTH {
        for field in ["screws", "bearings"] {
            let used = sum(field, b);
            assert!(used.len() >= 2);
            for (size, n) in used {
                assert_eq!(n, qty(&size), "{size} with {b}");
            }
        }
    }
    let mut ids: Vec<u64> = steps().iter().flat_map(|s| list(&s["fits"])).map(|v| v.as_u64().unwrap()).collect();
    ids.sort_unstable();
    assert_eq!(ids, [10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 30, 31, 32, 33, 34]);
    let printed: u64 = list(&guide()["parts"]).iter().filter(|p| p["source"] == "print").map(|p| p["qty"].as_u64().unwrap()).sum();
    let plates: u64 = list(&guide()["parts"]).iter().filter(|p| p["group"] == "Plates").map(|p| p["qty"].as_u64().unwrap()).sum();
    assert_eq!((printed, plates), (28, 7));
}

#[test]
fn every_step_is_whole_for_both_batteries() {
    assert_eq!(steps().iter().map(number).collect::<Vec<_>>(), (1..=35).collect::<Vec<u64>>());
    let stages: Vec<&str> = list(&guide()["stages"]).iter().map(|s| s["id"].as_str().unwrap()).collect();
    for b in BOTH {
        assert!(known_battery(b));
        let mut last = 0;
        for s in steps().iter().map(|s| step_for(s, Some(b))) {
            let n = number(&s);
            let at = stages.iter().position(|x| s["stage"] == *x).expect("a known stage");
            assert!(at >= last, "step {n} is out of order");
            last = at;
            assert!(!s["title"].as_str().unwrap().is_empty() && !list(&s["do"]).is_empty(), "step {n}");
            assert!(list(&s["needs"]).iter().all(|x| x.as_u64().unwrap() < n), "step {n} waits for a later one");
            let pages = list(&s["video"]).iter().chain(s.get("link"));
            assert!(pages.clone().all(|v| link(v.as_str().unwrap()).is_some()), "step {n}: {pages:?}");
            for c in list(&s["checks"]) {
                assert!(["short", "volts", "tick"].contains(&c["kind"].as_str().unwrap()), "step {n}");
            }
        }
    }
    assert!(guide()["links"].as_object().unwrap().values().all(|u| u.as_str().unwrap().starts_with("https://")));
    assert_eq!(link("nothing"), None);
}

/// Each wiring names only its own parts: following one never sends power through the other.
#[test]
fn the_two_wirings_are_not_mixed() {
    let text = |b: &str| steps().iter().filter(|s| s["wired"] == true).map(|s| step_for(s, Some(b))).map(|s| s["do"].to_string() + &s["lay"].to_string() + &s["checks"].to_string()).collect::<String>();
    let (np, li) = (text("np-f550"), text("18650"));
    for word in ["XT30", "ocker", "power terminals", "J13"] {
        assert!(!np.contains(word) && li.contains(word), "{word}");
    }
    for word in ["witch board", "ontact board", "lide switch", "VIN", "J14. It carries"] {
        assert!(np.contains(word) && !li.contains(word), "{word}");
    }
    for id in ["fuse", "switchboard", "slide", "rocker", "xt30", "battery-np", "battery-li", "speaker-np", "speaker-li"] {
        let p = list(&guide()["parts"]).iter().find(|p| p["id"] == id).unwrap();
        assert!(BOTH.contains(&p["battery"].as_str().unwrap()), "{id}");
    }
}

fn post(t: &T, v: Value) -> (u16, Value) {
    t.call("POST", "/api/build", v)
}
fn good(t: &T, v: Value) -> Value {
    let (code, r) = post(t, v.clone());
    assert_eq!(code, 200, "{v}: {r}");
    r
}
fn why(t: &T, v: Value) -> String {
    let (code, r) = post(t, v.clone());
    assert_eq!(code, 400, "{v}: {r}");
    r["error"].as_str().unwrap().into()
}
fn done(v: &Value) -> Vec<u64> {
    list(&v["steps"]).iter().filter(|s| s["done"] == true).map(number).collect()
}
fn pass_all(t: &T, n: u64) {
    let v = t.get("/api/build");
    for c in list(&v["steps"][n as usize - 1]["checks"]).to_vec() {
        let a = match c["kind"].as_str().unwrap() {
            "short" => json!("climbs"),
            "volts" => json!(c["low"].as_f64().unwrap() + 0.1),
            _ => json!(true),
        };
        good(t, json!({ "step": n, "check": c["id"], "value": a }));
    }
}

#[test]
fn wiring_waits_for_the_battery_and_the_power_test() {
    for battery in BOTH {
        let t = service(|_| ());
        assert_eq!(t.get("/api/build")["started"], false);
        for n in 1..=18 {
            good(&t, json!({ "step": n, "done": true }));
        }
        assert!(why(&t, json!({ "step": 19, "done": true })).contains("which battery"));
        assert!(why(&t, json!({ "battery": battery })).contains("every line"));
        why(&t, json!({ "battery": "aa", "checked": true }));
        let v = good(&t, json!({ "battery": battery, "checked": true }));
        assert_eq!((&v["next"], &v["fitted"].as_array().unwrap().len()), (&json!(19), &12));
        // No way around the test: not with a later step, nor without the readings.
        assert!(why(&t, json!({ "step": 22, "done": true })).contains("step 21"));
        good(&t, json!({ "step": 19, "done": true }));
        good(&t, json!({ "step": 20, "done": true }));
        assert!(why(&t, json!({ "step": 21, "done": true })).contains("checks"));
        for (bad, says) in [("-7.9", "swapped"), ("0", "No voltage"), ("5,2", "Too low"), ("12.6", "Too high")] {
            let v = good(&t, json!({ "step": 21, "check": "volts", "value": bad }));
            assert!(v["steps"][20]["checks"][1]["says"].as_str().unwrap().contains(says), "{bad}");
            good(&t, json!({ "step": 21, "check": "short", "value": "climbs" }));
            good(&t, json!({ "step": 21, "check": "out", "value": true }));
            why(&t, json!({ "step": 21, "done": true }));
        }
        for odd in [json!("lots"), json!("NaN"), json!("1e9"), json!(true)] {
            why(&t, json!({ "step": 21, "check": "volts", "value": odd }));
        }
        pass_all(&t, 21);
        for n in 21..=35 {
            pass_all(&t, n);
            good(&t, json!({ "step": n, "done": true }));
        }
        let v = t.get("/api/build");
        assert_eq!((&v["next"], &v["done"], v["fitted"].as_array().unwrap().len()), (&Value::Null, &json!(35), SERVOS));
        // A short found later takes back the test and everything wired after it, not the mechanics.
        let v = good(&t, json!({ "step": 21, "check": "short", "value": "zero" }));
        assert!(![21, 22, 29, 31, 32, 35].iter().any(|n| done(&v).contains(n)));
        assert!([18, 20, 23, 33, 34].iter().all(|n| done(&v).contains(n)));
    }
}

#[test]
fn another_battery_means_wiring_again() {
    let t = service(|_| ());
    good(&t, json!({ "battery": "np-f550", "checked": true }));
    for n in 1..=21 {
        pass_all(&t, n);
        good(&t, json!({ "step": n, "done": true }));
    }
    let same = good(&t, json!({ "battery": "np-f550", "checked": true }));
    assert_eq!(done(&same).len(), 21);
    let v = good(&t, json!({ "battery": "18650", "checked": true }));
    assert_eq!(done(&v), (1..=18).collect::<Vec<u64>>());
    assert!(v["steps"][20]["checks"][1]["answer"].is_null(), "the old reading is gone");
    assert!(v["steps"][19]["do"].to_string().contains("XT30"));
}

#[test]
fn progress_is_kept_and_a_changed_file_cannot_skip_the_test() {
    let dir = std::env::temp_dir().join(format!("geas-guide-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("duck-build.json");
    let mut b = Build::load(path.clone());
    b.change(&json!({ "battery": "18650", "checked": true })).unwrap();
    b.change(&json!({ "have": "servo", "on": true })).unwrap();
    b.change(&json!({ "step": 1, "done": true })).unwrap();
    assert_eq!(Build::load(path.clone()).view(), b.view());
    std::fs::write(&path, r#"{"started": true, "battery": "18650", "done": [1, 19, 20, 21, 22, 35, 99], "checks": {"21": {"volts": -7.9}}}"#).unwrap();
    let v = Build::load(path.clone()).view();
    assert_eq!(done(&v), [1, 19, 20]);
    let mut b = Build::load(path.clone());
    b.change(&json!({ "reset": true })).unwrap();
    assert_eq!((&b.view()["started"], &b.view()["battery"]), (&json!(false), &Value::Null));
    // What cannot be saved does not count.
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(b.change(&json!({ "step": 1, "done": true })).is_err());
    assert_eq!(b.view()["done"], 0);
}

#[test]
fn a_first_walk_needs_every_answer() {
    let t = service(|_| ());
    for k in ["stall", "held", "imu"] {
        assert_eq!(good(&t, json!({ "walk": k, "value": true }))["walk_ok"], false);
    }
    assert_eq!(good(&t, json!({ "walk": "neck", "value": "forward" }))["walk_ok"], false);
    assert_eq!(good(&t, json!({ "walk": "neck", "value": "back" }))["walk_ok"], true);
    assert_eq!(good(&t, json!({ "walk": "held", "value": false }))["walk_ok"], false);
    assert_eq!(good(&t, json!({ "walk": "connected", "value": true }))["walk"]["connected"], true);
    for odd in [json!({ "walk": "neck", "value": true }), json!({ "walk": "go", "value": true }), json!({ "step": 99, "done": true }), json!({ "have": "gold", "on": true }), json!({})] {
        why(&t, odd);
    }
}

#[test]
fn the_duck_s_own_words_are_read_and_nothing_is_guessed() {
    let state = |servos: Value, imu: Value, volts: Value| json!({ "t": "state", "robotd_ok": true, "servos": servos, "imu": { "status": imu }, "battery": { "volts": volts } });
    let level = |s: &Value, id: &str| ready(s)["lines"].as_array().unwrap().iter().find(|l| l["id"] == id).unwrap()["level"].as_str().unwrap().to_string();
    let fine = state(json!({ "online": 15, "total": 15, "stale": [], "hottest": { "name": "Knee", "c": 31 } }), json!("ok"), json!(7.9));
    assert_eq!((&ready(&fine)["ok"], &ready(&fine)["hottest_c"]), (&json!(true), &json!(31.0)));
    let few = state(json!({ "online": 14, "stale": ["Left knee"] }), json!("frozen"), json!(6.4));
    for id in ["servos", "imu", "battery"] {
        assert_eq!(level(&few, id), "bad", "{id}");
    }
    assert!(ready(&few)["lines"][1]["detail"].as_str().unwrap().contains("Left knee"));
    let silent = state(Value::Null, Value::Null, Value::Null);
    for id in ["servos", "imu", "battery"] {
        assert_eq!(level(&silent, id), "unknown", "{id}");
    }
    assert_eq!(ready(&silent)["ok"], false);
    assert_eq!(ready(&Value::Null)["ok"], false);
}
