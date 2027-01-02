// SPDX-License-Identifier: Apache-2.0
//! Building a microDuck, step by step: the guide (guides/microduck.json) and how far this person has come.
//!
//! The safety rules live here, not in the page: the battery decides which wiring is shown, a wiring step waits for
//! the power test, and a power test passes only on a reading that is right. The screens only show what this says.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::OnceLock;

use serde_json::{json, Value};

use crate::save_json;

pub const SERVOS: usize = 15;

/// The guide itself. Checked by the tests, so it is always an object with these lists.
pub fn guide() -> &'static Value {
    static G: OnceLock<Value> = OnceLock::new();
    G.get_or_init(|| serde_json::from_str(include_str!("../guides/microduck.json")).unwrap_or_default())
}

fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}

fn steps() -> &'static [Value] {
    list(&guide()["steps"])
}

fn number(step: &Value) -> u64 {
    step["n"].as_u64().unwrap_or(0)
}

/// A page of the guide's authors, by its name in the guide. The page never hands over an address.
pub fn link(name: &str) -> Option<&'static str> {
    guide()["links"][name].as_str()
}

/// A step as it is for this battery.
pub fn step_for(step: &Value, battery: Option<&str>) -> Value {
    let mut s = step.clone();
    let Some(o) = s.as_object_mut() else { return s };
    let by = o.remove("by_battery").unwrap_or_default();
    if let Some(changes) = battery.and_then(|b| by[b].as_object()) {
        for (k, v) in changes {
            if v.is_null() {
                o.remove(k);
            } else {
                o.insert(k.clone(), v.clone());
            }
        }
    }
    s
}

/// What one answer to a check means: `ok` only if it is right.
fn judge(check: &Value, answer: Option<&Value>) -> (bool, &'static str, String) {
    let Some(a) = answer else { return (false, "", String::new()) };
    match check["kind"].as_str() {
        Some("short") => match a.as_str() {
            Some("climbs") => (true, "ok", "Good. There is no short.".into()),
            _ => (false, "bad", "Stop. There is a short. Leave the battery out, and look for wires or solder that touch between plus and minus.".into()),
        },
        Some("volts") => {
            let (low, high) = (check["low"].as_f64().unwrap_or(0.0), check["high"].as_f64().unwrap_or(0.0));
            let label = check["label"].as_str().unwrap_or("");
            match a.as_f64() {
                None => (false, "", "Type the number your meter shows.".into()),
                Some(v) if v < -0.2 => (false, "bad", "Stop. Plus and minus are swapped. Switch off, disconnect the battery and rewire.".into()),
                Some(v) if v < 0.2 => (false, "bad", "No voltage. Switch off, disconnect the battery, then check the fuse, the switch and each joint.".into()),
                Some(v) if v < low => (false, "bad", format!("Too low: it should be {label}. Switch off and disconnect the battery. Charge it, then check the red wire, the fuse and the switch.")),
                Some(v) if v > high => (false, "bad", format!("Stop. Too high: it should be {label}. Switch off, disconnect the battery and check that it is the right one.")),
                Some(_) => (true, "ok", "Good. Plus is plus, and the voltage is right.".into()),
            }
        }
        Some("tick") => (a == true, if a == true { "ok" } else { "" }, String::new()),
        _ => (false, "", String::new()),
    }
}

/// What a person's answer may be; anything else is refused.
fn answer(check: &Value, v: &Value) -> Option<Value> {
    match check["kind"].as_str()? {
        "short" => v.as_str().filter(|s| ["climbs", "zero"].contains(s)).map(Into::into),
        "volts" => {
            let n = v.as_f64().or_else(|| v.as_str()?.trim().replace(',', ".").parse().ok())?;
            (n.is_finite() && n.abs() <= 100.0).then(|| n.into())
        }
        "tick" => v.as_bool().map(Into::into),
        _ => None,
    }
}

/// Before the first walk: what only a person can see.
const WALK: [&str; 4] = ["stall", "held", "neck", "imu"];
/// Ticked on the SD card page. The first walk does not wait for it: a duck that answers is connected.
const CONNECTED: &str = "connected";

#[derive(Default)]
pub struct Build {
    path: PathBuf,
    started: bool,
    battery: Option<String>,
    have: BTreeSet<String>,
    done: BTreeSet<u64>,
    /// step -> check -> answer
    checks: BTreeMap<u64, BTreeMap<String, Value>>,
    walk: BTreeMap<String, Value>,
}

impl Build {
    pub fn load(path: PathBuf) -> Self {
        let v: Value = std::fs::read(&path).ok().and_then(|t| serde_json::from_slice(&t).ok()).unwrap_or_default();
        let mut b = Self { path, started: v["started"] == true, ..Self::default() };
        b.battery = v["battery"].as_str().filter(|x| known_battery(x)).map(Into::into);
        b.have = list(&v["have"]).iter().filter_map(|x| x.as_str().map(Into::into)).collect();
        b.done = list(&v["done"]).iter().filter_map(Value::as_u64).collect();
        for (n, answers) in v["checks"].as_object().into_iter().flatten() {
            let Ok(n) = n.parse() else { continue };
            b.checks.insert(n, answers.as_object().into_iter().flatten().map(|(k, v)| (k.clone(), v.clone())).collect());
        }
        b.walk = v["walk"].as_object().into_iter().flatten().map(|(k, v)| (k.clone(), v.clone())).collect();
        // A file that someone changed, or an older guide's: a step that may not be done is not done.
        b.settle();
        b
    }

    fn save(&self) -> Result<(), String> {
        let checks: BTreeMap<String, &BTreeMap<String, Value>> = self.checks.iter().map(|(n, a)| (n.to_string(), a)).collect();
        save_json(&self.path, &json!({ "started": self.started, "battery": self.battery, "have": self.have, "done": self.done, "checks": checks, "walk": self.walk }))
    }

    fn step(&self, n: u64) -> Option<Value> {
        steps().iter().find(|s| number(s) == n).map(|s| step_for(s, self.battery.as_deref()))
    }

    /// Why this step cannot be marked done yet.
    fn blocked(&self, s: &Value) -> Option<String> {
        if s["wired"] == true && self.battery.is_none() {
            return Some("First check which battery you have. It decides the wiring.".into());
        }
        if let Some(n) = list(&s["needs"]).iter().filter_map(Value::as_u64).find(|n| !self.done.contains(n)) {
            return Some(format!("Finish step {n} first."));
        }
        let given = self.checks.get(&number(s));
        let passed = |c: &Value| judge(c, given.and_then(|g| g.get(c["id"].as_str()?))).0;
        list(&s["checks"]).iter().any(|c| !passed(c)).then(|| "Finish the checks on this page first.".into())
    }

    /// Take back every step that may no longer count as done, and what depended on it.
    fn settle(&mut self) {
        loop {
            let gone: Vec<u64> = self.done.iter().copied().filter(|n| self.step(*n).is_none_or(|s| self.blocked(&s).is_some())).collect();
            if gone.is_empty() {
                return;
            }
            self.done.retain(|n| !gone.contains(n));
        }
    }

    /// One change from the page. Saved before it counts.
    pub fn change(&mut self, v: &Value) -> Result<(), String> {
        let before = (self.started, self.battery.clone(), self.have.clone(), self.done.clone(), self.checks.clone(), self.walk.clone());
        let r = self.apply(v).and_then(|()| self.save());
        if r.is_err() {
            (self.started, self.battery, self.have, self.done, self.checks, self.walk) = before;
        }
        r
    }

    fn apply(&mut self, v: &Value) -> Result<(), String> {
        const ODD: &str = "The guide does not know that";
        if v["reset"] == true {
            *self = Self { path: std::mem::take(&mut self.path), ..Self::default() };
            return Ok(());
        }
        self.started = true;
        if let Some(b) = v["battery"].as_str() {
            if !known_battery(b) {
                return Err(ODD.into());
            }
            if v["checked"] != true {
                return Err("Check the battery first: every line has to be true.".into());
            }
            if self.battery.as_deref() != Some(b) {
                // The two wirings must not be mixed: what was wired for the other battery is not done.
                let differs = |n: &u64| steps().iter().any(|s| number(s) == *n && s["wired"] == true);
                self.done.retain(|n| !differs(n));
                self.checks.retain(|n, _| !differs(n));
                self.battery = Some(b.into());
            }
        } else if let Some(id) = v["have"].as_str() {
            if !list(&guide()["parts"]).iter().any(|p| p["id"] == id) {
                return Err(ODD.into());
            }
            if v["on"] == true { self.have.insert(id.into()) } else { self.have.remove(id) };
        } else if let Some(key) = v["walk"].as_str() {
            let a = &v["value"];
            let fits = if key == "neck" { ["back", "forward"].iter().any(|x| a == x) } else { a.is_boolean() };
            if !(WALK.contains(&key) || key == CONNECTED) || !fits {
                return Err(ODD.into());
            }
            self.walk.insert(key.into(), a.clone());
        } else if let Some(n) = v["step"].as_u64() {
            let s = self.step(n).ok_or(ODD)?;
            if let Some(id) = v["check"].as_str() {
                let c = list(&s["checks"]).iter().find(|c| c["id"] == id).ok_or(ODD)?;
                let given = self.checks.entry(n).or_default();
                if v["value"].is_null() || v["value"] == "" {
                    given.remove(id);
                } else {
                    given.insert(id.into(), answer(c, &v["value"]).ok_or("That is not a reading.")?);
                }
            } else if v["done"] == true {
                if let Some(why) = self.blocked(&s) {
                    return Err(why);
                }
                self.done.insert(n);
            } else if v["done"] == false {
                self.done.remove(&n);
            } else {
                return Err(ODD.into());
            }
        } else if v["start"] != true {
            return Err(ODD.into());
        }
        self.settle();
        Ok(())
    }

    /// The guide for this battery, with how far it is.
    pub fn view(&self) -> Value {
        let g = guide();
        let b = self.battery.as_deref();
        let mine = |p: &Value| p["battery"].is_null() || p["battery"].as_str() == b;
        let parts: Vec<Value> = list(&g["parts"])
            .iter()
            .filter(|p| mine(p))
            .map(|p| {
                let mut p = p.clone();
                p["have"] = p["id"].as_str().is_some_and(|i| self.have.contains(i)).into();
                p
            })
            .collect();
        let steps: Vec<Value> = steps()
            .iter()
            .map(|s| {
                let n = number(s);
                let mut s = step_for(s, b);
                let done = self.done.contains(&n);
                let why = self.blocked(&s);
                let given = self.checks.get(&n);
                for c in s.get_mut("checks").and_then(Value::as_array_mut).into_iter().flatten() {
                    let a = given.and_then(|g| g.get(c["id"].as_str()?));
                    let (_, level, text) = judge(c, a);
                    (c["answer"], c["level"], c["says"]) = (a.cloned().unwrap_or_default(), level.into(), text.into());
                }
                (s["done"], s["blocked"]) = (done.into(), why.into());
                s
            })
            .collect();
        let fits = |s: &Value| list(&s["fits"]).iter().filter_map(Value::as_u64).collect::<Vec<_>>();
        let fitted: Vec<u64> = steps.iter().filter(|s| s["done"] == true).flat_map(fits).collect();
        let needed = |p: &&Value| p["source"] != "optional" && p["source"] != "tool";
        let walk_ok = WALK.iter().all(|k| self.walk.get(*k).is_some_and(|a| *a == true || a == "back"));
        json!({
            "title": g["title"], "batteries": g["batteries"], "stages": g["stages"], "before": g["before"], "credit": g["credit"]["text"],
            "links": g["links"],
            "started": self.started, "battery": b, "parts": parts, "steps": steps,
            "missing": parts.iter().filter(needed).filter(|p| p["have"] != true).count(),
            "next": steps.iter().find(|s| s["done"] != true).map(|s| &s["n"]), "done": self.done.len(), "total": steps.len(),
            "fitted": fitted, "servos": SERVOS, "walk": self.walk, "walk_ok": walk_ok,
        })
    }
}

fn known_battery(b: &str) -> bool {
    list(&guide()["batteries"]).iter().any(|x| x["id"] == b)
}

/// What the duck says about itself, read once: is it ready for a first walk? Each line is ok, bad or unknown.
pub fn ready(state: &Value) -> Value {
    let (servos, imu, battery) = (&state["servos"], &state["imu"]["status"], state["battery"]["volts"].as_f64());
    let line = |id: &str, level: &str, title: String, detail: String| json!({ "id": id, "level": level, "title": title, "detail": detail });
    let mut out = vec![match state["robotd_ok"].as_bool() {
        Some(true) => line("program", "ok", "The duck's control program runs".into(), String::new()),
        _ => line("program", "bad", "The duck's control program does not answer".into(), "Look at the Logs page of its Studio.".into()),
    }];
    let online = servos["online"].as_u64();
    let silent = list(&servos["stale"]).iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", ");
    out.push(match online {
        Some(n) if n >= SERVOS as u64 => line("servos", "ok", format!("All {SERVOS} servos answer"), String::new()),
        Some(n) => line("servos", "bad", format!("{n} of {SERVOS} servos answer"), if silent.is_empty() { "Check the cable before the first silent one.".into() } else { format!("Silent: {silent}. Check the cable before the first one.") }),
        None => line("servos", "unknown", "The duck does not say how many servos answer".into(), String::new()),
    });
    out.push(match imu.as_str() {
        Some("ok") => line("imu", "ok", "The balance sensor answers".into(), String::new()),
        Some("missing") => line("imu", "bad", "No balance sensor".into(), "Check its cable to the hub.".into()),
        Some("frozen") => line("imu", "bad", "The balance sensor sends the same reading again and again".into(), "Check its cable to the hub.".into()),
        Some("unverified") => line("imu", "bad", "The balance sensor is not calibrated yet".into(), "Do IMU Setup in the duck's Studio.".into()),
        _ => line("imu", "unknown", "The duck does not report its balance sensor".into(), String::new()),
    });
    out.push(match battery {
        Some(v) if v > 8.6 => line("battery", "bad", format!("Battery {v:.1} V: too high"), "Switch the duck off and check the battery.".into()),
        Some(v) if v >= 7.0 => line("battery", "ok", format!("Battery {v:.1} V"), String::new()),
        Some(v) => line("battery", "bad", format!("Battery {v:.1} V: charge it first"), String::new()),
        None => line("battery", "unknown", "The duck does not report its battery".into(), String::new()),
    });
    let hottest = servos["hottest"]["c"].as_f64();
    json!({ "ok": out.iter().all(|l| l["level"] == "ok"), "lines": out, "online": online, "hottest_c": hottest })
}

#[cfg(test)]
#[path = "guide_tests.rs"]
mod tests;
