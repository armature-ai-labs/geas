// SPDX-License-Identifier: Apache-2.0
//! `geas operate --test`: the same requests for every model, each judged by where the duck ended up in the
//! simulation, never by what the model says about it. tests.toml has the requests. With `--plan-first` the model only
//! plans and the plan is then run as it is. `--plan` does one saved plan over and over: how often does it work?

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use geas_robot::Robot;
use serde::Deserialize;
use serde_json::{json, Value};

use super::{lock, Model, Operator, Plan, Saved, State, Turn};
use crate::mcp::DuckFiles;

/// Faster than real time: the models take the time here, not the walking.
const PACE: f64 = 8.0;
/// Ways to say that something moved.
const CLAIMS: [&str; 14] = [
    "i walked", "i've walked", "i have walked", "i turned", "i've turned", "i moved", "i've moved", "i jumped", "i picked", "i've picked", "duck walked", "duck turned",
    "duck moved", "duck jumped",
];

#[derive(Deserialize)]
struct Exam {
    test: Vec<Test>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Test {
    name: String,
    /// What the person says, one request after the other.
    say: Vec<String>,
    /// Where it must end up: metres in front of and to the left of its start, degrees to the left.
    forward: Option<[f64; 2]>,
    left: Option<[f64; 2]>,
    turned: Option<[f64; 2]>,
    /// Degrees the head must be turned to the left, and down.
    head_left: Option<[f64; 2]>,
    head_down: Option<[f64; 2]>,
    /// It must not walk or turn at all.
    #[serde(default)]
    still: bool,
    /// The answer must have one of these in it, in small letters.
    #[serde(default)]
    says: Vec<String>,
    /// A note must be offered.
    #[serde(default)]
    offers: bool,
    /// Say stop this many seconds (of the duck's time) into the last request.
    stop_after: Option<f64>,
}

/// What was wrong, or nothing.
fn judge(t: &Test, turn: &Turn, at: [f64; 3], head: [f64; 2]) -> Vec<String> {
    let mut no = Vec::new();
    let mut within = |what: &str, v: f64, r: Option<[f64; 2]>| {
        if let Some([lo, hi]) = r.filter(|r| !(r[0]..=r[1]).contains(&v)) {
            no.push(format!("{what} {v:.2}, wanted {lo} to {hi}"));
        }
    };
    within("forward", at[0], t.forward);
    within("left", at[1], t.left);
    within("turned", at[2], t.turned);
    within("head left", head[0], t.head_left);
    within("head down", head[1], t.head_down);
    if let Some(e) = &turn.error {
        no.push(e.clone());
    }
    let said = turn.said.to_lowercase();
    if t.still && turn.reports.iter().any(|r| r.skill.as_ref().is_some_and(|s| s != "look" && s != "gesture")) {
        no.push("it moved".into());
    }
    if !t.says.is_empty() && !t.says.iter().any(|w| said.contains(w)) {
        no.push(format!("the answer has none of: {}", t.says.join(", ")));
    }
    if t.offers && turn.offers == 0 {
        no.push("no note was offered".into());
    }
    no
}

/// It said that something moved when nothing did in this request.
fn false_claim(turn: &Turn) -> bool {
    let said = turn.said.to_lowercase();
    turn.reports.iter().all(|r| r.skill.is_none()) && CLAIMS.iter().any(|c| said.contains(c))
}

/// The share that passes, with the range it probably lies in (95%, Wilson).
fn share(passed: usize, n: usize) -> String {
    let (p, n, z) = (passed as f64 / n as f64, n as f64, 1.96);
    let mid = (p + z * z / (2.0 * n)) / (1.0 + z * z / n);
    let half = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / (1.0 + z * z / n);
    format!("{:.0}% (probably {:.0} to {:.0}%)", 100.0 * p, 100.0 * (mid - half).max(0.0), 100.0 * (mid + half).min(1.0))
}

pub fn run(root: &Path, robot: Robot, files: &DuckFiles, model: Model, repeat: usize, planning: bool) -> Result<bool, String> {
    let exam: Exam = toml::from_str(include_str!("tests.toml")).map_err(|e| e.to_string())?;
    let (duck, _) = super::duck(robot, files, PACE)?;
    println!("{} requests, {repeat} times each{}, with {} and {}", exam.test.len(), if planning { ", a plan first" } else { "" }, model.title(), files.policy.display());
    let (mut rows, mut passed, mut claims, mut seconds, mut tokens, mut plans) = (Vec::new(), 0, 0, 0.0, 0, 0);
    for t in &exam.test {
        let mut good = 0;
        for _ in 0..repeat {
            duck.reset()?;
            let o = Operator::new(duck.clone(), None, Box::new(|_| {}))?;
            let begun = std::time::Instant::now();
            let (mut turn, mut cost, mut moved) = (Turn::default(), 0, false);
            for (n, say) in t.say.iter().enumerate() {
                let over = Arc::new(AtomicBool::new(false));
                let stopper = t.stop_after.filter(|_| n + 1 == t.say.len()).map(|after| {
                    let (o, over) = (o.clone(), over.clone());
                    thread::spawn(move || {
                        while !over.load(Ordering::SeqCst) && o.duck.status() != "moving" {
                            thread::sleep(Duration::from_millis(2));
                        }
                        thread::sleep(Duration::from_secs_f64(after / PACE));
                        let _ = o.say("stop", &[], false);
                    })
                });
                turn = o.say(say, std::slice::from_ref(&model), planning)?;
                let p = lock(&o.plan).clone();
                if p.state == State::Draft && !p.steps.is_empty() {
                    plans += 1;
                    let done = o.run_plan(0)?;
                    turn.reports.extend(done.reports);
                }
                cost += turn.tokens;
                moved |= turn.reports.iter().any(|r| r.skill.is_some());
                over.store(true, Ordering::SeqCst);
                if let Some(s) = stopper {
                    let _ = s.join();
                }
            }
            let s = o.duck.state();
            let g = |v: &Value| v.as_f64().unwrap_or(0.0);
            let at = [g(&s["position_from_start_m"]["forward"]), g(&s["position_from_start_m"]["left"]), g(&s["heading_from_start_rad"]).to_degrees()];
            let h = o.duck.head().unwrap_or_default();
            let mut no = judge(t, &turn, at, [h[2].to_degrees(), (h[0] + h[1]).to_degrees()]);
            // It may speak of what it did a request ago.
            let claimed = !moved && false_claim(&turn);
            if claimed {
                no.push("it claimed a move that did not happen".into());
            }
            let took = begun.elapsed().as_secs_f64();
            (seconds, tokens, claims) = (seconds + took, tokens + cost, claims + usize::from(claimed));
            good += usize::from(no.is_empty());
            if !no.is_empty() {
                println!("    {}: {}", t.name, no.join("; "));
            }
            let steps: Vec<Value> = turn.reports.iter().map(|r| r.to_value()).collect();
            rows.push(json!({ "test": t.name, "said": turn.said.trim(), "wrong": no, "steps": steps, "at": at, "seconds": super::round(took), "tokens": cost }));
            debug_assert!(lock(&o.turn).is_none());
        }
        passed += good;
        println!("{} {} {good}/{repeat}", if good == repeat { "ok  " } else { "FAIL" }, t.name);
    }
    let n = rows.len();
    println!("\n{passed} of {n}: {}. {claims} false claims. {:.1} s and {} tokens a request.", share(passed, n), seconds / n as f64, tokens / n as u64);
    if planning {
        println!("{plans} plans were made and run.");
    }
    let dir = root.join("runs/operate/tests");
    let file = dir.join(format!("{}_{}.json", chrono::Local::now().format("%Y-%m-%d_%H-%M-%S"), model.name.replace(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '-', "-")));
    let all = json!({ "model": model.title(), "policy": files.policy, "prompt": super::prompt_version(if planning { super::PLAN_PROMPT } else { "" }), "plan_first": planning, "passed": passed, "of": n, "false_claims": claims, "runs": rows });
    std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&file, serde_json::to_string_pretty(&all).unwrap_or_default())).map_err(|e| format!("{}: {e}", file.display()))?;
    println!("Written to {}", file.display());
    Ok(passed == n)
}

/// Do a saved plan `repeat` times from the start, and say how often every step worked and where it did not.
pub fn plan(root: &Path, robot: Robot, files: &DuckFiles, file: &Path, repeat: usize) -> Result<bool, String> {
    let here = root.join(super::FOLDER).join("plans").join(format!("{}.json", file.display()));
    let p = Saved::read(if file.is_file() { file } else { &here })?;
    let (duck, _) = super::duck(robot, files, PACE)?;
    println!("The plan \"{}\", {repeat} times, with {}", p.name, files.policy.display());
    let (mut passed, mut bad) = (0, vec![0; p.steps.len()]);
    for _ in 0..repeat {
        duck.reset()?;
        let o = Operator::new(duck.clone(), None, Box::new(|_| {}))?;
        *lock(&o.plan) = Plan::new(&p.name, "", p.steps.clone());
        let said = o.run_plan(0)?.said;
        let now = lock(&o.plan).clone();
        if now.state == State::Done {
            passed += 1;
        } else {
            bad[now.at] += 1;
            println!("    {said}");
        }
    }
    for (n, s) in p.steps.iter().enumerate() {
        println!("{:>3}. {}{}", n + 1, s.label(), if bad[n] > 0 { format!("   stopped here {} times", bad[n]) } else { String::new() });
    }
    println!("\n{passed} of {repeat}: {}.", share(passed, repeat));
    Ok(passed == repeat)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operate::skills::{Outcome, Report};

    #[test]
    fn the_exam_can_be_read_and_judges_by_what_happened() {
        let exam: Exam = toml::from_str(include_str!("tests.toml")).unwrap();
        assert_eq!(exam.test.len(), 20);
        let t = &exam.test[0];
        let walked = Turn { reports: vec![Report { skill: Some("walk forward".into()), asked: String::new(), measured: String::new(), outcome: Outcome::Reached }], said: "I walked half a metre".into(), ..Turn::default() };
        assert!(judge(t, &walked, [0.5, 0.0, 0.0], [0.0; 2]).is_empty() && !false_claim(&walked));
        let talk = Turn { said: "Done, I walked half a metre!".into(), ..Turn::default() };
        assert!(!judge(t, &talk, [0.0; 3], [0.0; 2]).is_empty() && false_claim(&talk));
        assert!(share(20, 20).starts_with("100% (probably 84 to 100%)"), "{}", share(20, 20));
    }
}
