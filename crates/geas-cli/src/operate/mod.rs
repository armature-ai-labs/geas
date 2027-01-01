// SPDX-License-Identifier: Apache-2.0
//! `geas operate`: talk to a simulated duck. A language model picks skills; everything that keeps the duck honest
//! is outside it. Stopping needs no model, limits are in the skills and the robot's profile, every skill is
//! measured after it ran, and only a person can clear a stop, stand the duck up or have a note kept.
//!
//! The app runs this with `--json`: one JSON message per line, requests on stdin ([`Session`]) and events on stdout.

mod exam;
pub mod llm;
mod memory;
pub mod own;
mod plan;
mod skills;

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use geas_core::duck::Duck;
use geas_core::env::Look;
use geas_core::policy::Policy;
use geas_robot::Robot;
use serde_json::{json, Value};

use crate::mcp::DuckFiles;
use crate::sim::{Body, SimRobot};
use llm::{Call, Fail, Model, Msg};
use memory::{tidy, Memory};
use plan::{Plan, Saved, Shelf, State, Step};
use skills::{Outcome, Report};

const PROMPT: &str = include_str!("prompt.md");
/// Added when the person wants to see a plan before anything moves.
const PLAN_PROMPT: &str = include_str!("plan_prompt.md");
/// Most answers a model may give to one request, so that it cannot go on for ever.
const MOST_STEPS: usize = 12;
/// Requests the model still sees.
const TALK: usize = 10;
/// The log of every conversation with this duck, and what is remembered about it.
const FOLDER: &str = "runs/operate/microduck-simulated";
/// Language models that Geas runs itself, in the workspace.
const MODELS: &str = "models";

type Out = Box<dyn Fn(Value) + Send + Sync>;

pub struct Operator {
    pub duck: Arc<SimRobot>,
    memory: Mutex<Memory>,
    talk: Mutex<Vec<Msg>>,
    /// The request being worked on: the flag that ends it.
    turn: Mutex<Option<Arc<AtomicBool>>>,
    /// Notes the model offered to keep, until the person answers.
    offers: Mutex<Vec<(u64, String)>>,
    /// The plan on the screen.
    plan: Mutex<Plan>,
    shelf: Shelf,
    log: Mutex<Option<(PathBuf, std::fs::File)>>,
    out: Out,
}

/// What one request came to.
#[derive(Debug, Default)]
pub struct Turn {
    pub said: String,
    pub reports: Vec<Report>,
    pub offers: usize,
    /// Why no model answered.
    pub error: Option<String>,
    pub tokens: u64,
}

/// A model's plan, if every line of it can be done.
fn write_plan(c: &Call, planned: &mut Vec<Step>) -> (String, Outcome) {
    if c.name != "make_plan" {
        return ("nothing can move now: the person wants to see a plan first. Use make_plan".into(), Outcome::Refused);
    }
    let lines = c.args["steps"].as_str().unwrap_or("").lines().filter(|l| !l.trim().is_empty());
    let steps = lines.map(|l| skills::from_words(l).map(|m| Step::of(&m))).collect::<Result<Vec<_>, _>>().and_then(|s| plan::check(&s));
    match steps {
        Err(why) => (format!("not on the screen: {why}. Make the whole plan again"), Outcome::Refused),
        Ok(s) if s.is_empty() => ("the plan has no steps".into(), Outcome::Refused),
        Ok(s) => {
            *planned = s;
            (json!({ "on_the_screen": Plan::new("", "", planned.clone()).in_words(), "result": "nothing is done yet; the person can run it" }).to_string(), Outcome::Reached)
        }
    }
}

/// The language to answer in, by the letters the person used. Small models otherwise stay in the language they began in.
fn language(text: &str) -> &'static str {
    const LETTERS: [(char, char, &str); 9] = [
        ('\u{900}', '\u{97f}', "Hindi, or Marathi if the words above are"),
        ('\u{980}', '\u{9ff}', "Bengali"),
        ('\u{a00}', '\u{a7f}', "Punjabi"),
        ('\u{a80}', '\u{aff}', "Gujarati"),
        ('\u{b00}', '\u{b7f}', "Odia"),
        ('\u{b80}', '\u{bff}', "Tamil"),
        ('\u{c00}', '\u{c7f}', "Telugu"),
        ('\u{c80}', '\u{cff}', "Kannada"),
        ('\u{d00}', '\u{d7f}', "Malayalam"),
    ];
    let own = text.chars().find_map(|c| LETTERS.iter().find(|l| (l.0..=l.1).contains(&c)));
    match own {
        Some(l) => l.2,
        None if text.is_ascii() => "English, or the language of the words above if they are in another",
        None => "the language of the words above",
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Operator {
    /// `folder`: none keeps nothing on disk.
    fn new(duck: Arc<SimRobot>, folder: Option<PathBuf>, out: Out) -> Result<Arc<Self>, String> {
        let shelf = Shelf(folder.as_ref().map(|d| d.join("plans")));
        let log = match &folder {
            None => None,
            Some(d) => Some(open_log(d)?),
        };
        Ok(Arc::new(Self {
            duck,
            memory: Mutex::new(Memory::open(folder)?),
            talk: Mutex::default(),
            turn: Mutex::default(),
            offers: Mutex::default(),
            plan: Mutex::default(),
            shelf,
            log: Mutex::new(log),
            out,
        }))
    }

    /// Tell whoever listens, and write it down.
    fn tell(&self, v: Value) {
        if let Some((_, f)) = lock(&self.log).as_mut() {
            let mut line = json!({ "at": chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, false) });
            line.as_object_mut().unwrap().extend(v.as_object().cloned().unwrap_or_default());
            let _ = writeln!(f, "{line}");
        }
        (self.out)(v);
    }

    /// End what is going on. The duck stays on its feet.
    pub fn halt(&self) {
        if let Some(t) = lock(&self.turn).as_ref() {
            t.store(true, Ordering::SeqCst);
        }
    }

    /// The emergency stop: nothing moves until the person puts the duck back.
    pub fn emergency_stop(&self) {
        self.duck.stop();
        self.halt();
        self.tell(json!({ "ev": "emergency_stop" }));
    }

    /// Only ever called for the person: no skill and no model leads here.
    pub fn stand_up(&self) -> Result<(), String> {
        if lock(&self.turn).is_some() {
            return Err("still finishing the last request; try again in a moment".into());
        }
        self.duck.reset()?;
        self.tell(json!({ "ev": "stood_up" }));
        Ok(())
    }

    fn new_talk(&self) -> Result<(), String> {
        if lock(&self.turn).is_some() {
            return Err("still working on the last request".into());
        }
        lock(&self.talk).clear();
        lock(&self.offers).clear();
        self.tell(json!({ "ev": "new_talk" }));
        Ok(())
    }

    fn answer_offer(&self, id: u64, yes: bool) -> Result<(), String> {
        let text = {
            let mut o = lock(&self.offers);
            let n = o.iter().position(|x| x.0 == id).ok_or("that note was already answered")?;
            o.remove(n).1
        };
        if yes {
            lock(&self.memory).keep(&text)?;
        }
        (self.out)(json!({ "ev": "offer_answered", "id": id, "yes": yes }));
        self.tell_memory();
        Ok(())
    }

    fn change_memory(&self, change: impl FnOnce(&mut Memory) -> Result<(), String>) -> Result<(), String> {
        change(&mut lock(&self.memory))?;
        self.tell_memory();
        Ok(())
    }

    /// Delete everything kept about this duck and the people who talked to it: notes, records and conversations.
    fn forget_all(&self) -> Result<(), String> {
        self.new_talk()?;
        let mut log = lock(&self.log);
        if let Some((path, _)) = log.take() {
            let dir = path.parent().unwrap_or(Path::new("."));
            for f in std::fs::read_dir(dir).map_err(|e| e.to_string())?.flatten() {
                std::fs::remove_file(f.path()).map_err(|e| format!("{}: {e}", f.path().display()))?;
            }
            *log = Some(open_log(dir.parent().unwrap_or(dir))?);
        }
        drop(log);
        self.change_memory(Memory::forget_all)
    }

    /// Not written to the log: a note that is deleted should not live on there.
    fn tell_memory(&self) {
        let m = lock(&self.memory).to_value();
        (self.out)(json!({ "ev": "memory", "memory": m }));
    }

    /// Work on one request until it is done, stopped or given up. `models`: the first is asked; the next ones
    /// only when it cannot be reached. `planning`: nothing moves, the skills become a plan on the screen.
    pub fn say(&self, text: &str, models: &[Model], planning: bool) -> Result<Turn, String> {
        let text = text.trim();
        if text.is_empty() {
            return Err("say something first".into());
        }
        // Before anything else, and whatever else is going on.
        if is_stop(text) {
            let working = lock(&self.turn).is_some();
            self.halt();
            self.tell(json!({ "ev": "person", "text": text }));
            if !working {
                let said = "Nothing was moving. I'm standing still.".to_string();
                self.tell(json!({ "ev": "say", "text": said, "by": "Geas" }));
                return Ok(Turn { said, ..Turn::default() });
            }
            return Ok(Turn::default());
        }
        let plan = lock(&self.plan).clone();
        let shown = if planning && !plan.steps.is_empty() { format!(" The plan on the screen now: {}.", plan.in_words()) } else { String::new() };
        self.ask(text, &format!("{text}\n\n[Answer in {}.{shown}", language(text)), text, models, planning, 0)
    }

    /// `shown` to the person, `text` to the model, which still lacks where the duck is.
    fn ask(&self, shown: &str, text: &str, request: &str, models: &[Model], planning: bool, new_ways: usize) -> Result<Turn, String> {
        if models.is_empty() {
            return Err("choose a model first".into());
        }
        let cancel = self.begin()?;
        let begun = Instant::now();
        self.tell(json!({ "ev": "person", "text": shown }));
        let mut turn = Turn::default();
        self.add(Msg::Person(format!("{text} Where the duck is now: {}]", skills::place(&self.duck))));
        let mut planned = planning.then(Vec::new);
        self.work(models, &cancel, &mut turn, &mut planned);
        if let Some(steps) = planned.filter(|p| !p.is_empty() && turn.error.is_none() && !cancel.load(Ordering::SeqCst)) {
            *lock(&self.plan) = Plan { new_ways, ..Plan::new(request, request, steps) };
            self.tell_plan();
        }
        *lock(&self.turn) = None;
        self.tell(json!({ "ev": "done", "seconds": round(begun.elapsed().as_secs_f64()), "tokens": turn.tokens, "error": turn.error }));
        Ok(turn)
    }

    /// One thing at a time: take the turn, or say that it is taken.
    fn begin(&self) -> Result<Arc<AtomicBool>, String> {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut t = lock(&self.turn);
        if t.is_some() {
            return Err("still working on the last request. Say stop to end it".into());
        }
        *t = Some(cancel.clone());
        Ok(cancel)
    }

    fn work(&self, models: &[Model], cancel: &AtomicBool, turn: &mut Turn, planned: &mut Option<Vec<Step>>) {
        let tools = if planned.is_some() { skills::planning_tools() } else { skills::tools() };
        let more = if planned.is_some() { PLAN_PROMPT } else { "" };
        let mut use_model = 0;
        for _ in 0..MOST_STEPS {
            let system = format!("{PROMPT}{more}{}", lock(&self.memory).prompt());
            let talk = lock(&self.talk).clone();
            let (reply, by, took) = loop {
                let m = &models[use_model];
                self.tell(json!({ "ev": "thinking", "model": m.title() }));
                let t = Instant::now();
                match llm::ask(m, &system, &tools, &talk, cancel) {
                    Ok(r) => break (r, m, t.elapsed()),
                    Err(Fail::Cancelled) => return self.stopped(turn),
                    Err(Fail::Unreachable(why)) if use_model + 1 < models.len() => {
                        use_model += 1;
                        self.tell(json!({ "ev": "switched", "from": m.title(), "to": models[use_model].title(), "why": why }));
                    }
                    Err(Fail::Unreachable(why) | Fail::Refused(why)) => {
                        turn.error = Some(why);
                        return;
                    }
                }
            };
            turn.tokens += reply.tokens_in + reply.tokens_out;
            self.tell(json!({ "ev": "answered", "model": by.title(), "local": by.local(), "seconds": round(took.as_secs_f64()),
                "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out, "cost": reply.cost, "prompt": prompt_version(more) }));
            self.add(Msg::Model { text: reply.text.clone(), calls: reply.calls.clone(), raw: reply.raw, by: (by.provider.clone(), by.name.clone()) });
            if !reply.text.is_empty() {
                self.tell(json!({ "ev": "say", "text": reply.text, "by": by.title() }));
                turn.said += &reply.text;
                turn.said.push('\n');
            }
            if reply.calls.is_empty() {
                if reply.text.is_empty() {
                    turn.error = Some(format!("{} answered with nothing", by.title()));
                }
                return;
            }
            let mut halted = None;
            for c in &reply.calls {
                // One that did not work out ends the plan it was part of.
                let (text, bad) = match halted {
                    Some(why) => (format!("not started: {why}"), true),
                    None => {
                        let (text, outcome) = match planned {
                            Some(p) if c.name != "remember" && c.name != "check_position" => write_plan(c, p),
                            _ => self.step(c, cancel, turn),
                        };
                        halted = match outcome {
                            Outcome::Stopped => Some("the person stopped it"),
                            Outcome::Fell => Some("the duck fell over"),
                            Outcome::FellShort | Outcome::Refused => Some("the step before it did not work out. Decide again"),
                            Outcome::Reached => None,
                        };
                        (text, outcome != Outcome::Reached)
                    }
                };
                self.add(Msg::Result { id: c.id.clone(), text, bad });
            }
            if cancel.load(Ordering::SeqCst) {
                return self.stopped(turn);
            }
        }
        turn.error = Some(format!("this took more than {MOST_STEPS} steps, so Geas ended it here. Ask again to go on"));
    }

    fn stopped(&self, turn: &mut Turn) {
        let said = match self.duck.status() {
            "stopped" => "Stopped. Nothing moves until you stand me up again.",
            "fallen" => "Stopped, but I fell over. Only you can stand me up again.",
            _ => "Stopped. I'm standing still.",
        };
        // The next model should know, in words, why the last request just ends.
        self.add(Msg::Model { text: said.into(), calls: Vec::new(), raw: Value::Null, by: Default::default() });
        self.tell(json!({ "ev": "say", "text": said, "by": "Geas" }));
        turn.said += said;
    }

    fn step(&self, c: &Call, cancel: &AtomicBool, turn: &mut Turn) -> (String, Outcome) {
        if c.name == "remember" {
            return match tidy(c.args["note"].as_str().unwrap_or("")) {
                Err(why) => (why, Outcome::Refused),
                Ok(text) => {
                    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                    let id = NEXT.fetch_add(1, Ordering::SeqCst);
                    lock(&self.offers).push((id, text.clone()));
                    turn.offers += 1;
                    (self.out)(json!({ "ev": "offer", "id": id, "text": text }));
                    ("The person is being asked on the screen whether to keep this. It is not saved yet.".into(), Outcome::Reached)
                }
            };
        }
        let r = self.act(&c.name, &c.args, cancel);
        let answer = (json!({ "asked": r.asked, "measured": r.measured, "result": r.outcome.word(), "now": skills::place(&self.duck) }).to_string(), r.outcome);
        turn.reports.push(r);
        answer
    }

    /// Do one skill, measure it and keep count of it.
    fn act(&self, skill: &str, args: &Value, cancel: &AtomicBool) -> Report {
        let (m, args) = match skills::read(skill, args) {
            Ok(m) => (Ok(m.clone()), m.args()),
            Err(r) => (Err(r), args.clone()),
        };
        self.tell(json!({ "ev": "step_began", "skill": skill, "args": args }));
        let r = m.map_or_else(|r| r, |m| skills::run(&self.duck, &m, cancel));
        self.tell(json!({ "ev": "step", "skill": skill, "report": r.to_value() }));
        if r.skill.is_some() {
            if let Err(e) = self.change_memory(|m| m.count(&r)) {
                self.tell(json!({ "ev": "problem", "text": e }));
            }
        }
        r
    }

    fn tell_plan(&self) {
        let p = lock(&self.plan).to_value();
        self.tell(json!({ "ev": "plan", "plan": p }));
    }

    fn tell_plans(&self) {
        let (good, bad) = self.shelf.list();
        let plans: Vec<Value> = good.into_iter().map(|(id, name)| json!({ "id": id, "name": name })).collect();
        (self.out)(json!({ "ev": "plans", "plans": plans, "damaged": bad }));
    }

    /// Put a plan on the screen in place of the one there: the person wrote or changed it. What was measured goes,
    /// because it belonged to the old one.
    fn set_plan(&self, name: &str, steps: &[Step]) -> Result<(), String> {
        // Held until the plan is in place, so that none can begin in between.
        let turn = lock(&self.turn);
        if turn.is_some() {
            return Err("wait until the duck is done, or stop it, before you change the plan".into());
        }
        let steps = plan::check(steps)?;
        {
            let mut p = lock(&self.plan);
            let request = if steps.is_empty() { String::new() } else { p.request.clone() };
            *p = Plan::new(name, &request, steps);
        }
        self.tell_plan();
        Ok(())
    }

    /// Do the plan on the screen from step `from` (the first is 0). Needs no model. Ends at the first step that does
    /// not work out.
    pub fn run_plan(&self, from: usize) -> Result<Turn, String> {
        let cancel = self.begin()?;
        let begun = Instant::now();
        let mut turn = Turn::default();
        let steps = {
            let mut p = lock(&self.plan);
            if from >= p.steps.len() {
                // The plan is let go first: everywhere else the turn is taken before the plan.
                drop(p);
                *lock(&self.turn) = None;
                return Err("there is no such step in the plan".into());
            }
            // Only a plan that came to its end earns new tries. One that replaced another keeps the count.
            if p.state == State::Done {
                p.new_ways = 0;
            }
            (p.state, p.at) = (State::Running, from);
            p.reports[from..].fill(None);
            p.steps.clone()
        };
        self.tell(json!({ "ev": "plan_began", "from": from }));
        for (n, s) in steps.iter().enumerate().skip(from) {
            lock(&self.plan).at = n;
            self.tell_plan();
            if cancel.load(Ordering::SeqCst) {
                break;
            }
            let r = self.act(&s.skill, &s.args, &cancel);
            let good = r.outcome == Outcome::Reached;
            lock(&self.plan).reports[n] = Some(r.clone());
            turn.reports.push(r);
            if !good {
                break;
            }
        }
        let (said, words) = {
            let mut p = lock(&self.plan);
            let good = p.reports.last().is_some_and(|r| r.as_ref().is_some_and(|r| r.outcome == Outcome::Reached));
            p.state = if good { State::Done } else { State::Stopped };
            (p.ending(), p.in_words())
        };
        // For the model, when the person goes on talking.
        self.add(Msg::Person(format!("[The person ran the plan on the screen. What was measured: {words}. {said}]")));
        self.tell_plan();
        self.tell(json!({ "ev": "say", "text": said, "by": "Geas" }));
        turn.said = said;
        *lock(&self.turn) = None;
        self.tell(json!({ "ev": "done", "seconds": round(begun.elapsed().as_secs_f64()), "tokens": 0, "error": null }));
        Ok(turn)
    }

    /// Have a model plan what is left after a step that did not work out. Only so many times: then it is for the person.
    fn new_way(&self, models: &[Model]) -> Result<Turn, String> {
        let p = lock(&self.plan).clone();
        if p.state != State::Stopped {
            return Err("the plan did not stop at a step".into());
        }
        if p.new_ways >= plan::NEW_WAYS {
            return Err(format!("the rest was planned anew {} times already. Change the plan yourself, or ask for something else", plan::NEW_WAYS));
        }
        let goal = if p.request.is_empty() { "Do what this plan was for".to_string() } else { p.request.clone() };
        let text = format!(
            "{goal}\n\n[This was asked before, and the plan for it stopped. So far: {}. {} Steps that worked are done: do not plan them again. Plan what is left to do from where the duck is now, in another way if the same would fail again. Answer in {}.",
            p.in_words(), p.ending(), language(&p.request),
        );
        self.ask(&format!("Find another way from step {}", p.at + 1), &text, &goal, models, true, p.new_ways + 1)
    }

    fn add(&self, m: Msg) {
        let mut t = lock(&self.talk);
        t.push(m);
        // Cut at a request, so that no result is left without its call.
        let asks: Vec<usize> = t.iter().enumerate().filter(|(_, m)| matches!(m, Msg::Person(_))).map(|(n, _)| n).collect();
        if asks.len() > TALK {
            let n = asks[asks.len() - TALK];
            t.drain(..n);
        }
    }
}

fn open_log(folder: &Path) -> Result<(PathBuf, std::fs::File), String> {
    let dir = folder.join("conversations");
    let path = dir.join(format!("{}.jsonl", chrono::Local::now().format("%Y-%m-%d_%H-%M-%S-%3f")));
    std::fs::create_dir_all(&dir)
        .and_then(|_| std::fs::OpenOptions::new().create(true).append(true).open(&path))
        .map(|f| (path.clone(), f))
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn round(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// Changes whenever the prompt or a skill's description does, so a run can be compared with its like.
fn prompt_version(more: &str) -> String {
    let tools: String = if more.is_empty() { skills::tools() } else { skills::planning_tools() }.iter().map(|t| format!("{}{}{}", t.name, t.about, t.params)).collect();
    let h = PROMPT.bytes().chain(more.bytes()).chain(tools.bytes()).fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    format!("{:08x}", h >> 32)
}

/// Whether the whole message is a stop. English, Hindi, Kannada, Telugu and Tamil, in Latin letters or their own.
fn is_stop(text: &str) -> bool {
    const STOP: [&str; 15] = ["stop", "halt", "freeze", "ruko", "ruk", "roko", "nillu", "nilli", "aagu", "aagandi", "रुको", "रुक", "ನಿಲ್ಲು", "ఆగు", "நில்"];
    let t = text.to_lowercase();
    let words: Vec<&str> = t.split(|c: char| c.is_whitespace() || ",.!?\"'।".contains(c)).filter(|w| !w.is_empty()).collect();
    // "Stop it now" stops; "stop when you are at the start" is a request.
    (1..=3).contains(&words.len()) && words.iter().any(|w| STOP.contains(w)) && !words.iter().any(|w| ["don", "dont", "not", "never", "mat", "when", "after", "at"].contains(w))
}

/// One simulated duck for whoever operates it.
fn duck(robot: Robot, f: &DuckFiles, pace: f64) -> Result<(Arc<SimRobot>, Look), String> {
    let d = Duck::new(&f.robot_dir, &f.params, &f.servo, f.straight_legs, Policy::load(&f.policy)?)?;
    let look = d.look();
    Ok((SimRobot::start_at(robot, Body::Duck(Box::new(d)), pace), look))
}

fn look_value(l: &Look) -> Value {
    // Tenths of a millimetre keep this a quarter of the size.
    let meshes: Vec<Value> = l.meshes.iter().map(|m| json!({ "v": m.corners.iter().map(|x| (x * 1e4).round() as i32).collect::<Vec<_>>(), "f": m.triangles })).collect();
    let pieces: Vec<Value> = l.pieces.iter().map(|p| json!({ "mesh": p.mesh, "body": p.body, "pos": p.pos, "quat": p.quat, "rgb": p.rgb })).collect();
    json!({ "meshes": meshes, "pieces": pieces })
}

/// Requests and events as lines of JSON.
struct Session {
    o: Arc<Operator>,
    /// Where the workspace keeps language models.
    models: PathBuf,
}

impl Session {
    /// One request. Returns an error to show, if it could not be done.
    fn receive(&self, m: &Value) -> Result<(), String> {
        let o = &self.o;
        let text = || m["text"].as_str().unwrap_or("").to_string();
        let model = |v: &Value| {
            let s = |k: &str| v[k].as_str().unwrap_or("");
            if s("provider") == "local" && s("url") == own::HERE {
                return own::file(&self.models, s("model")).map(|f| Model::own(&f));
            }
            Model::new(s("provider"), s("model"), s("url"), s("key"))
        };
        let all = || m["models"].as_array().into_iter().flatten().map(model).collect::<Result<Vec<_>, _>>();
        // What takes a while runs beside, so that a stop can come in.
        let beside = |work: Box<dyn FnOnce(&Operator) -> Result<(), String> + Send>| {
            let o = o.clone();
            thread::spawn(move || {
                if let Err(e) = work(&o) {
                    (o.out)(json!({ "ev": "problem", "text": e }));
                }
            });
            Ok(())
        };
        let id = || m["id"].as_str().unwrap_or("");
        match m["do"].as_str().unwrap_or("") {
            "say" => {
                // A stop must work even when the rest of the message is wrong.
                let models = if is_stop(&text()) { Vec::new() } else { all()? };
                let (text, planning) = (text(), m["plan"] == true);
                beside(Box::new(move |o| o.say(&text, &models, planning).map(drop)))
            }
            "plan_set" => {
                let r = serde_json::from_value::<Vec<Step>>(m["steps"].clone()).map_err(|e| format!("not a plan: {e}"));
                // Said at the plan, not in the conversation: that is where the person is looking.
                if let Err(e) = r.and_then(|s| o.set_plan(m["name"].as_str().unwrap_or(""), &s)) {
                    (o.out)(json!({ "ev": "plan_refused", "text": e }));
                }
                Ok(())
            }
            "plan_run" => {
                let from = m["from"].as_u64().unwrap_or(0) as usize;
                beside(Box::new(move |o| o.run_plan(from).map(drop)))
            }
            "plan_new_way" => {
                let models = all()?;
                beside(Box::new(move |o| o.new_way(&models).map(drop)))
            }
            "plan_save" => {
                let p = lock(&o.plan).clone();
                o.shelf.save(&p)?;
                o.tell_plans();
                Ok(())
            }
            "plan_open" => {
                let s = o.shelf.open(id())?;
                o.set_plan(&s.name, &s.steps)?;
                lock(&o.plan).request.clear();
                Ok(())
            }
            "plan_delete" => {
                o.shelf.delete(id())?;
                o.tell_plans();
                Ok(())
            }
            "halt" => {
                o.halt();
                Ok(())
            }
            "emergency_stop" => {
                o.emergency_stop();
                Ok(())
            }
            "stand_up" => o.stand_up(),
            "new_talk" => o.new_talk(),
            "offer" => o.answer_offer(m["id"].as_u64().unwrap_or(0), m["yes"] == true),
            "keep" => o.change_memory(|k| k.keep(&text())),
            "forget" => o.change_memory(|k| k.forget(m["id"].as_u64().unwrap_or(0))),
            "forget_all" => o.forget_all(),
            "models" => {
                let (o, asked) = (o.clone(), model(m)?);
                thread::spawn(move || {
                    let r = llm::models(&asked, &AtomicBool::new(false));
                    let (names, error) = match r {
                        Ok(n) => (n, None),
                        Err(Fail::Refused(e) | Fail::Unreachable(e)) => (Vec::new(), Some(e)),
                        Err(Fail::Cancelled) => return,
                    };
                    (o.out)(json!({ "ev": "models", "provider": asked.provider, "models": names, "error": error }));
                });
                Ok(())
            }
            "find_local" => {
                let (o, folder) = (o.clone(), self.models.clone());
                thread::spawn(move || {
                    let ours = own::files(&folder);
                    let ours = (!ours.is_empty()).then(|| json!({ "name": "Geas", "url": own::HERE, "models": ours }));
                    let others = llm::LOCAL
                        .iter()
                        .filter_map(|(name, url)| {
                            let names = llm::models(&Model::new("local", "", url, "").ok()?, &AtomicBool::new(false)).ok()?;
                            Some(json!({ "name": name, "url": url, "models": names }))
                        });
                    let found: Vec<Value> = ours.into_iter().chain(others).collect();
                    (o.out)(json!({ "ev": "local", "servers": found }));
                });
                Ok(())
            }
            other => Err(format!("no request \"{other}\"")),
        }
    }
}

fn print_line(v: &Value) {
    let mut o = std::io::stdout().lock();
    // Whoever listened may be gone; the reading loop ends then.
    let _ = writeln!(o, "{v}").and_then(|_| o.flush());
}

/// `geas operate --json`, for the app.
pub fn serve(root: &Path, robot: Robot, files: &DuckFiles) -> Result<(), String> {
    let (duck, look) = duck(robot, files, 1.0)?;
    let o = Operator::new(duck, Some(root.join(FOLDER)), Box::new(|v| print_line(&v)))?;
    print_line(&json!({ "ev": "look", "look": look_value(&look) }));
    print_line(&json!({
        "ev": "hello", "robot": o.duck.robot.name, "simulated": true, "policy": files.policy, "servo": files.servo,
        "straight_legs": files.straight_legs, "prompt": prompt_version(""), "forms": skills::forms(),
    }));
    o.tell_memory();
    o.tell_plan();
    o.tell_plans();
    let watched = Arc::downgrade(&o);
    thread::spawn(move || {
        let mut last = Value::Null;
        while let Some(o) = watched.upgrade() {
            let s = o.duck.state();
            let poses: Vec<f64> = o.duck.poses().unwrap_or_default().iter().map(|x| (x * 1e4).round() / 1e4).collect();
            let now = json!({ "ev": "duck", "status": s["status"], "position": s["position_from_start_m"], "heading": s["heading_from_start_rad"],
                "speed": s["speed_m_s"], "tilt": s["tilt_rad"], "poses": poses });
            drop(o);
            if now != last {
                print_line(&now);
                last = now;
            }
            thread::sleep(Duration::from_millis(40));
        }
    });
    let s = Session { o: o.clone(), models: root.join(MODELS) };
    for line in std::io::stdin().lock().lines().map_while(Result::ok).filter(|l| !l.trim().is_empty()) {
        let r = serde_json::from_str::<Value>(&line).map_err(|e| format!("not JSON: {e}")).and_then(|m| s.receive(&m));
        if let Err(e) = r {
            print_line(&json!({ "ev": "problem", "text": e }));
        }
    }
    o.emergency_stop();
    Ok(())
}

/// `geas operate` in a terminal.
pub fn chat(root: &Path, robot: Robot, files: &DuckFiles, models: Vec<Model>) -> Result<(), String> {
    let (duck, _) = duck(robot, files, 1.0)?;
    let show = |v: Value| match v["ev"].as_str().unwrap_or("") {
        "say" => println!("duck: {}", v["text"].as_str().unwrap_or("")),
        "step" => println!("      {}: {} ({})", v["report"]["asked"].as_str().unwrap_or(""), v["report"]["measured"].as_str().unwrap_or(""), v["report"]["result"].as_str().unwrap_or("")),
        "switched" => println!("      {}. Going on with {}", v["why"].as_str().unwrap_or(""), v["to"].as_str().unwrap_or("")),
        "offer" => println!("      keep this note? \"{}\"  /yes {} or /no {}", v["text"].as_str().unwrap_or(""), v["id"], v["id"]),
        "problem" => println!("      {}", v["text"].as_str().unwrap_or("")),
        "plan" if v["plan"]["state"] == "draft" => {
            for (n, s) in v["plan"]["steps"].as_array().into_iter().flatten().enumerate() {
                println!("      {}. {}", n + 1, s["label"].as_str().unwrap_or(""));
            }
            println!("      /run does this plan");
        }
        "done" if v["error"].is_string() => println!("      {}", v["error"].as_str().unwrap_or("")),
        _ => {}
    };
    let o = Operator::new(duck, Some(root.join(FOLDER)), Box::new(show))?;
    println!("A simulated microDuck. Ask it to walk, turn, look or nod. \"stop\" stops it; /plan and a request shows a plan first; /up stands it up again, /quit ends.");
    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
        let line = line.trim().to_string();
        let id = || line.split_whitespace().nth(1).and_then(|n| n.parse().ok()).unwrap_or(0);
        let r = match line.split_whitespace().next() {
            None => Ok(()),
            Some("/quit") => break,
            Some("/up") => o.stand_up(),
            Some("/yes") => o.answer_offer(id(), true),
            Some("/no") => o.answer_offer(id(), false),
            Some(word) => {
                let (o, models, run, planning) = (o.clone(), models.clone(), word == "/run", word == "/plan");
                let text = if planning { line["/plan".len()..].to_string() } else { line.clone() };
                thread::spawn(move || {
                    let r = if run { o.run_plan(0) } else { o.say(&text, &models, planning) };
                    if let Err(e) = r {
                        println!("      {e}");
                    }
                });
                Ok(())
            }
        };
        if let Err(e) = r {
            println!("      {e}");
        }
    }
    Ok(())
}

pub use exam::{plan as test_plan, run as test};

#[cfg(test)]
mod tests;
