// SPDX-License-Identifier: Apache-2.0
//! Remembering what a robot saw: `geas memory`. A search always finds something, so nothing it finds is believed
//! before the picture has been opened and looked at. If the thing is in none of the likeliest pictures, the answer
//! is that it does not remember seeing one.
//!
//! Two programs do the work: geas-memory keeps the moments, geas-llm turns words and pictures into numbers and looks.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use base64::prelude::{Engine as _, BASE64_STANDARD};
use clap::{Args, Subcommand};
use serde_json::{json, Value};

use crate::map;
use crate::operate::{llm::Fail, own};

pub type R<T> = Result<T, String>;

/// Pictures of one moment count once: this many seconds apart, they show much the same.
const SAME: f64 = 3.0;
/// From here on it says that it saw the thing. One half: more likely than not.
const SURE: f64 = 0.5;
/// From here on it says so without "may", and looks no further.
const VERY: f64 = 0.9;
/// Of the pictures this close around the best match, the sharpest is opened, if it fits nearly as well.
const AROUND: f64 = 1.0;
const NEARLY: f64 = 0.8;
/// Pictures read for one detail, at most, and for a count, which must come out the same in two.
const TELL: usize = 3;
const COUNT: usize = 5;
/// Pictures that are opened because the map says so, at most.
const HINTS: usize = 2;
/// Things on the map that are looked at for one count.
const ALL: usize = 20;
/// Steps to follow a thing back to when it came into view, or on to when it left.
const FOLLOW: usize = 12;

#[derive(Subcommand)]
pub enum Cmd {
    /// Bring in the pictures of a recording: a folder with index.json, a list of {t, picture, x, y}
    Import {
        recording: PathBuf,
        #[command(flatten)]
        with: With,
    },
    /// Ask whether, when and where something was seen, for example: geas memory recall "a teddy bear" --in my-memory
    Recall {
        /// What to look for. Without it, one on each line of the input
        what: Option<String>,
        /// The first time it was seen
        #[arg(long)]
        first: bool,
        /// The last time it was seen
        #[arg(long, conflicts_with = "first")]
        last: bool,
        /// How many pictures to open at most
        #[arg(long, default_value_t = 6)]
        looks: usize,
        /// Answers as JSON
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        with: With,
    },
    /// Read what is in the pictures, for `geas memory things`. Slow, about 8 seconds a view; it can be stopped and goes on later
    Map {
        #[command(flatten)]
        with: With,
    },
    /// List the things on the map: what, where, and when it was first and last seen. Needs no model
    Things {
        /// Only these, such as "chair"
        name: Option<String>,
        /// Also what was seen only once, from afar: often a mistake
        #[arg(long)]
        all: bool,
        #[arg(long)]
        json: bool,
        /// The memory's folder
        #[arg(long = "in", value_name = "MEMORY")]
        memory: PathBuf,
    },
    /// Ask a whole question, for example: geas memory ask "What colour was the sofa?" --in my-memory
    Ask {
        /// Without it, one question on each line of the input
        question: Option<String>,
        /// How many pictures to open at most
        #[arg(long, default_value_t = 6)]
        looks: usize,
        /// Answers as JSON
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        with: With,
    },
}

#[derive(Args)]
pub struct With {
    /// The memory's folder
    #[arg(long = "in", value_name = "MEMORY")]
    memory: PathBuf,
    /// The language model that looks (default: the smallest in models/ that has its picture part beside it)
    #[arg(long)]
    model: Option<PathBuf>,
    /// Its picture part: an mmproj file, or the original model file
    #[arg(long, requires = "model")]
    eyes: Option<PathBuf>,
    /// The folder of the SigLIP2 model that finds pictures (default: the one in models/)
    #[arg(long)]
    find: Option<PathBuf>,
}

/// The program that keeps the moments.
pub struct Store {
    child: Child,
    to: ChildStdin,
    from: BufReader<ChildStdout>,
}

impl Store {
    pub fn open(folder: &Path) -> R<Store> {
        let me = std::env::current_exe().and_then(|p| p.canonicalize()).map_err(|e| e.to_string())?;
        let name = format!("geas-memory{}", std::env::consts::EXE_SUFFIX);
        // Beside geas in a release; where its own workspace builds it in the source.
        let source = me.ancestors().skip(1).take(4).map(|d| d.join("memory/target/release").join(&name));
        let p = std::iter::once(me.with_file_name(&name)).chain(source).find(|p| p.is_file()).ok_or("geas-memory is not built: cd memory && cargo build --release")?;
        let mut child = Command::new(p).arg(folder).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
        let (to, from) = (child.stdin.take().unwrap(), BufReader::new(child.stdout.take().unwrap()));
        let mut s = Store { child, to, from };
        s.ask(json!({ "do": "stats" }))?;
        Ok(s)
    }
    pub fn ask(&mut self, v: Value) -> R<Value> {
        let gone = |_| "the memory could not be opened, or it stopped".to_string();
        writeln!(self.to, "{v}").and_then(|_| self.to.flush()).map_err(gone)?;
        let mut line = String::new();
        self.from.read_line(&mut line).map_err(gone)?;
        let r: Value = serde_json::from_str(&line).map_err(|_| gone(std::io::Error::other("")))?;
        if r["ok"] == true { Ok(r) } else { Err(r["why"].as_str().unwrap_or("the memory refused").into()) }
    }
}
impl Drop for Store {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// What recall needs of the models. A trait, so that the search can be tested without them.
pub trait Sight {
    /// The words as numbers, and the name of the model that made them.
    fn words(&mut self, what: &str) -> R<(String, Vec<f32>)>;
    /// How sure it is, from 0 to 1, that `what` is in the picture.
    fn look(&mut self, picture: &str, what: &str) -> R<f64>;
    /// A whole question as a search. None if it asks for nothing that can be seen.
    fn search(&mut self, question: &str) -> R<Option<Search>>;
    /// An answer to the question, read off the picture.
    fn tell(&mut self, picture: &str, question: &str) -> R<String>;
    /// How many, in the picture. None if it does not show all of them.
    fn count(&mut self, picture: &str, question: &str) -> R<Option<u64>>;
    /// Which of these names can mean `what`: a couch is a sofa.
    fn named(&mut self, what: &str, names: &[String]) -> R<Vec<String>>;
}

/// What a question is after.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Wants {
    Whether,
    Where,
    When,
    /// How many, in one place: drawers in a cabinet.
    Count,
    /// How many in all, in different places: robots in a building.
    All,
    /// Something only the picture can tell.
    Detail,
}
#[derive(Clone, PartialEq, Debug)]
pub struct Search {
    pub what: String,
    pub which: Which,
    pub wants: Wants,
}

pub struct Engine {
    name: String,
    url: String,
    agent: ureq::Agent,
}
impl Engine {
    fn post(&self, path: &str, body: Value) -> R<Value> {
        let mut r = self.agent.post(&format!("{}/{path}", self.url)).send_json(body).map_err(|e| format!("the model did not answer: {e}"))?;
        let v: Value = r.body_mut().read_json().map_err(|e| format!("the model did not answer: {e}"))?;
        match v["error"]["message"].as_str() {
            Some(e) => Err(e.into()),
            None => Ok(v),
        }
    }
    /// What the language model says about a picture.
    fn read(&self, picture: &str, ask: &str, most: u32) -> R<String> {
        let parts = json!([{ "type": "image_url", "image_url": { "url": format!("data:image/jpeg;base64,{picture}") } }, { "type": "text", "text": ask }]);
        let v = self.post("chat/completions", json!({ "messages": [{ "role": "user", "content": parts }], "temperature": 0, "max_tokens": most }))?;
        v["choices"][0]["message"]["content"].as_str().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).ok_or_else(|| "the model gave no answer".into())
    }
    fn vector(&self, kind: &str, x: &str) -> R<(String, Vec<f32>)> {
        let v = self.post("vectors", json!({ kind: [x] }))?;
        let list = v[kind][0].as_array().ok_or("the model gave no vector")?.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
        Ok((v["model"].as_str().unwrap_or("").into(), list))
    }
}
impl Sight for Engine {
    fn words(&mut self, what: &str) -> R<(String, Vec<f32>)> {
        self.vector("words", what)
    }
    fn look(&mut self, picture: &str, what: &str) -> R<f64> {
        self.post("look", json!({ "picture": picture, "for": what }))?["sure"].as_f64().ok_or_else(|| "the model gave no answer".into())
    }
    fn search(&mut self, question: &str) -> R<Option<Search>> {
        let tool = json!({ "type": "function", "function": { "name": "search_memory", "description": "Find one thing in the pictures the robot took",
            "parameters": { "type": "object", "properties": {
                "what": { "type": "string", "description": "The thing to find, as somebody would describe it who sees the picture, with a or an: \"a green bicycle next to a wall\". Keep what the question says about how it looks and what is near it. Leave out what the question wants to know. If it asks about a part or a row of something, name the larger thing with it." },
                "which": { "type": "string", "enum": ["best", "first", "last"], "description": "first or last only if the question asks for the first or the last time, or when something began, appeared, ended or was last there. Otherwise best." },
                "wants": { "type": "string", "enum": ["whether", "where", "when", "count", "count_all", "detail"], "description": "whether: only if it was seen at all. where: the place. when: the time. count: how many in one spot, such as on one shelf or in one cabinet. count_all: how many there were in all, when the question names no spot. detail: anything else, such as its colour, what kind, open or closed." } },
                "required": ["what", "which", "wants"] } } });
        let m = [json!({ "role": "system", "content": "A robot took pictures on its way. A person asks the robot about them. Turn the question into one search: call search_memory once. Do not answer the question." }), json!({ "role": "user", "content": question })];
        let v = self.post("chat/completions", json!({ "messages": m, "tools": [tool], "temperature": 0, "max_tokens": 200 }))?;
        let args = v["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].as_str().unwrap_or("");
        let Ok(a) = serde_json::from_str::<Value>(args) else { return Ok(None) };
        let what = a["what"].as_str().unwrap_or("").trim().trim_end_matches(['.', '?']).to_string();
        if what.is_empty() {
            return Ok(None);
        }
        let which = match a["which"].as_str() { Some("first") => Which::First, Some("last") => Which::Last, _ => Which::Best };
        let wants = match a["wants"].as_str() { Some("whether") => Wants::Whether, Some("where") => Wants::Where, Some("when") => Wants::When, Some("count") => Wants::Count, Some("count_all") => Wants::All, _ => Wants::Detail };
        Ok(Some(Search { what, which, wants }))
    }
    fn tell(&mut self, picture: &str, question: &str) -> R<String> {
        self.read(picture, &format!("You are a robot and took this picture. A person asks you: {question}\nAnswer in one short sentence, from what can be seen in the picture. Only if the picture does not show it at all, say: I can't tell."), 80)
    }
    fn named(&mut self, what: &str, names: &[String]) -> R<Vec<String>> {
        let ask = format!("A robot wrote down the names of things it saw:\n{}\n\nA person asks about: {what}\nWhich of these names can be that thing? Another word for the same thing counts, something that is only near it does not. Answer with those names as they are written above, one on each line, at most 8. If there are none, say: none", names.join("\n"));
        let v = self.post("chat/completions", json!({ "messages": [{ "role": "user", "content": ask }], "temperature": 0, "max_tokens": 80 }))?;
        let said: Vec<String> = v["choices"][0]["message"]["content"].as_str().unwrap_or("").lines().map(|l| l.trim().trim_start_matches(['-', '*', ' ']).to_lowercase()).collect();
        Ok(names.iter().filter(|n| said.contains(n)).cloned().collect())
    }
    fn count(&mut self, picture: &str, question: &str) -> R<Option<u64>> {
        let s = self.read(picture, &format!("You are a robot and took this picture. A person asks you: {question}\nCount them one by one in the picture. If some are cut off by the edge of the picture, or hidden, or it does not show them, say: I can't tell. Otherwise answer with the number alone, in digits."), 80)?;
        // It was seen in this moment, so none means that this picture does not show it.
        Ok(s.split(|c: char| !c.is_ascii_digit()).find_map(|n| n.parse().ok()).filter(|n| *n > 0))
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Which {
    /// Where it can be seen best.
    Best,
    First,
    Last,
}

/// `{"seen": true, "maybe": false, "moment": {...}, "sure": 0.97, "looked": 2, "of": 411}`, or `seen` false.
pub fn recall(store: &mut Store, sight: &mut dyn Sight, what: &str, which: Which, looks: usize) -> R<Value> {
    recall_from(store, sight, what, which, looks, &[])
}
/// As `recall`, and it also opens these moments, where the map says that there is one: for the best one after all others, and
/// for the first or last in the order of time.
fn recall_from(store: &mut Store, sight: &mut dyn Sight, what: &str, which: Which, looks: usize, hints: &[Value]) -> R<Value> {
    let what = what.trim();
    if what.is_empty() {
        return Err("say what to look for".into());
    }
    let of = store.ask(json!({ "do": "stats" }))?["moments"].clone();
    let (_, v) = sight.words(what)?;
    // Enough that one long look at the same thing does not fill the list.
    let found = store.ask(json!({ "do": "recall", "vector": v, "limit": 50 * looks.max(1) }))?["found"].take();
    let time = |m: &Value| m["time"].as_f64().unwrap_or(0.0);
    let mut tried: Vec<Value> = Vec::new();
    for (i, m) in found.as_array().into_iter().flatten().map(|m| (looks, m)).chain(hints.iter().map(|m| (looks + HINTS, m))).filter(|(_, m)| m["picture_bytes"].as_u64() > Some(0)) {
        if tried.len() < i && tried.iter().all(|t| (time(t) - time(m)).abs() > SAME || t["map"] != m["map"]) {
            tried.push(m.clone());
        }
    }
    // Of the same moment, the sharpest. A memory made before pictures were measured has no numbers: then the best match.
    let (score, sharp) = (|m: &Value| m["score"].as_f64().unwrap_or(0.0), |m: &Value| m["facts"]["sharp"].as_f64().unwrap_or(0.0));
    for m in tried.iter_mut().filter(|m| hints.iter().all(|h| h["id"] != m["id"])) {
        let near = found.as_array().into_iter().flatten().filter(|n| n["map"] == m["map"] && n["picture_bytes"].as_u64() > Some(0) && (time(n) - time(m)).abs() <= AROUND && score(n) >= NEARLY * score(m));
        if let Some(n) = near.max_by(|a, b| sharp(a).total_cmp(&sharp(b))).filter(|n| sharp(n) > sharp(m)) {
            *m = n.clone();
        }
    }
    match which {
        Which::Best => {}
        Which::First => tried.sort_by(|a, b| time(a).total_cmp(&time(b))),
        Which::Last => tried.sort_by(|a, b| time(b).total_cmp(&time(a))),
    }
    let mut looked = 0;
    let mut see = |store: &mut Store, m: &Value| -> R<f64> {
        looked += 1;
        let p = store.ask(json!({ "do": "picture", "id": m["id"] }))?;
        sight.look(p["picture"].as_str().unwrap_or(""), what)
    };
    let mut best: Option<(f64, Value)> = None;
    for m in tried {
        let sure = see(store, &m)?;
        if sure >= SURE && best.as_ref().is_none_or(|b| sure > b.0) {
            best = Some((sure, m));
            if which != Which::Best || sure >= VERY {
                break;
            }
        }
    }
    // To the edge: the pictures before it, one by one, until two in a row do not show it any more.
    if let (Some((_, m)), true) = (&best, which != Which::Best) {
        let (t, map) = (time(m), m["map"].clone());
        let (since, until) = if which == Which::First { (t - 60.0, t) } else { (t, t + 60.0) };
        let mut look = json!({ "do": "recall", "since": since, "until": until, "limit": 100_000 });
        if map.is_string() {
            look["map"] = map;
        }
        let near = store.ask(look)?["found"].take();
        // The memory gives the newest first.
        let mut near: Vec<Value> = near.as_array().into_iter().flatten().filter(|n| n["id"] != m["id"] && n["picture_bytes"].as_u64() > Some(0)).cloned().collect();
        if which == Which::Last {
            near.reverse();
        }
        let mut missed = 0;
        for n in near.into_iter().take(FOLLOW) {
            let sure = see(store, &n)?;
            if sure >= SURE {
                (best, missed) = (Some((sure, n)), 0);
            } else {
                missed += 1;
                if missed == 2 {
                    break;
                }
            }
        }
    }
    Ok(match best {
        Some((sure, m)) => json!({ "seen": true, "maybe": sure < VERY, "what": what, "moment": m, "sure": sure, "looked": looked, "of": of }),
        None => json!({ "seen": false, "what": what, "looked": looked, "of": of }),
    })
}

/// The pictures of the same moment: the one that was found, then the others, the sharpest first. The thing may be cut off or turned away in one.
fn same_moment(store: &mut Store, m: &Value) -> R<Vec<Value>> {
    let t = m["time"].as_f64().unwrap_or(0.0);
    let mut look = json!({ "do": "recall", "since": t - SAME, "until": t + SAME, "limit": 100_000 });
    if m["map"].is_string() {
        look["map"] = m["map"].clone();
    }
    let near = store.ask(look)?["found"].take();
    let sharp = |m: &Value| m["facts"]["sharp"].as_f64().unwrap_or(0.0);
    let mut near: Vec<Value> = near.as_array().into_iter().flatten().filter(|n| n["id"] != m["id"] && n["picture_bytes"].as_u64() > Some(0)).cloned().collect();
    near.sort_by(|a, b| sharp(b).total_cmp(&sharp(a)));
    near.insert(0, m.clone());
    Ok(near)
}

/// What the pictures say, and the moments it was read from. `None` if they do not show it.
fn told(store: &mut Store, sight: &mut dyn Sight, question: &str, m: &Value) -> R<(Option<String>, Vec<Value>)> {
    for m in same_moment(store, m)?.into_iter().take(TELL) {
        let p = store.ask(json!({ "do": "picture", "id": m["id"] }))?;
        let said = sight.tell(p["picture"].as_str().unwrap_or(""), question)?;
        if !said.to_lowercase().replace('\u{2019}', "'").contains("can't tell") {
            return Ok((Some(said), vec![m["id"].clone()]));
        }
    }
    Ok((None, Vec::new()))
}

/// Models guess at numbers, so one picture is not believed: two have to give the same.
fn counted(store: &mut Store, sight: &mut dyn Sight, question: &str, m: &Value) -> R<(Option<String>, Vec<Value>)> {
    let mut counts: Vec<(u64, Value)> = Vec::new();
    for m in same_moment(store, m)?.into_iter().take(COUNT) {
        let p = store.ask(json!({ "do": "picture", "id": m["id"] }))?;
        let Some(n) = sight.count(p["picture"].as_str().unwrap_or(""), question)? else { continue };
        if let Some((_, other)) = counts.iter().find(|c| c.0 == n) {
            return Ok((Some(format!("I counted {n}, in two pictures.")), vec![other.clone(), m["id"].clone()]));
        }
        counts.push((n, m["id"].clone()));
    }
    let said: Vec<String> = counts.iter().map(|c| c.0.to_string()).collect();
    let told = match said.as_slice() {
        [] => None,
        [n] => Some(format!("I am not sure how many. I counted {n}, but only in one picture.")),
        [n @ .., last] => Some(format!("I am not sure how many. I counted {} and {last}, in different pictures.", n.join(", "))),
    };
    Ok((told, counts.into_iter().map(|c| c.1).collect()))
}

/// What the map adds to a question: its things, and the moments they were seen in.
pub struct Map {
    things: Vec<map::Thing>,
    moments: std::collections::HashMap<u64, Value>,
}
impl Map {
    pub fn of(store: &mut Store) -> R<Map> {
        let all = map::moments(store)?;
        let things = map::things(&all).into_iter().filter(map::Thing::sure).collect();
        Ok(Map { things, moments: all.into_iter().filter_map(|m| Some((m["id"].as_u64()?, m))).collect() })
    }
    fn called(&self, sight: &mut dyn Sight, what: &str) -> R<Vec<&map::Thing>> {
        let names: std::collections::BTreeSet<String> = self.things.iter().map(|t| t.name.clone()).collect();
        if names.is_empty() {
            return Ok(Vec::new());
        }
        let names = sight.named(what, &names.into_iter().collect::<Vec<_>>())?;
        let mut t: Vec<&map::Thing> = self.things.iter().filter(|t| names.contains(&t.name)).collect();
        t.sort_by_key(|t| std::cmp::Reverse(t.seen.len()));
        Ok(t)
    }
}

/// How many there are in different places: each on the map is looked at once, in the picture that shows it best.
fn over_all(store: &mut Store, sight: &mut dyn Sight, what: &str, map: &Map, things: &[&map::Thing]) -> R<Option<Value>> {
    let mut is: Vec<(f64, &map::Thing)> = Vec::new();
    for t in things.iter().take(ALL) {
        let p = store.ask(json!({ "do": "picture", "id": t.best() }))?;
        let sure = sight.look(p["picture"].as_str().unwrap_or(""), what)?;
        if sure >= SURE {
            is.push((sure, t));
        }
    }
    // In one place only, or nowhere: then a picture of it says more.
    if is.len() < 2 {
        return Ok(None);
    }
    let n: u64 = is.iter().map(|t| t.1.n).sum();
    let places: Vec<String> = is.iter().map(|(_, t)| { let a = t.at.map(|a| format!("{:.1}, {:.1} m", a.at[0], a.at[1])).unwrap_or_default(); if t.n > 1 { format!("{} at {a}", t.n) } else { a } }).collect();
    let more = if things.len() > ALL { " There may be more: I did not check all of them." } else { "" };
    let answer = format!("I know of {n}, in {} places: {}.{more}", is.len(), places.join("; "));
    Ok(Some(json!({ "seen": true, "maybe": false, "what": what, "moment": map.moments.get(&is[0].1.best()), "sure": is.iter().map(|t| t.0).fold(1.0, f64::min), "looked": things.len().min(ALL), "of": map.moments.len(), "n": n,
        "places": is.iter().map(|t| t.1.at.map(|a| a.at)).collect::<Vec<_>>(), "told": answer, "told_from": is.iter().map(|t| t.1.best()).collect::<Vec<_>>(), "answer": answer })))
}

/// As `recall`, with `question`, `wants`, `told` (a detail or a count), `told_from` (the moments it was read from) and `answer`, a sentence.
pub fn answer(store: &mut Store, sight: &mut dyn Sight, map: &Map, question: &str, looks: usize) -> R<Value> {
    let question: String = question.trim().chars().take(1000).collect();
    if question.is_empty() {
        return Err("ask something".into());
    }
    let Some(s) = sight.search(&question)? else {
        return Ok(json!({ "seen": false, "question": question, "looked": 0, "answer": "I could not turn this into something to look for. Ask about a thing I may have seen." }));
    };
    let things = map.called(sight, &s.what)?;
    if s.wants == Wants::All && things.len() > 1 {
        if let Some(mut v) = over_all(store, sight, &s.what, map, &things)? {
            v["question"] = json!(question);
            v["which"] = json!("best");
            v["wants"] = json!("all");
            return Ok(v);
        }
    }
    let hints: Vec<Value> = things
        .iter()
        .filter_map(|t| {
            let id = match s.which { Which::Best => t.best(), Which::First => t.seen[0].0, Which::Last => t.seen.last().unwrap().0 };
            map.moments.get(&id).cloned()
        })
        .collect();
    let mut v = recall_from(store, sight, &s.what, s.which, looks, &hints)?;
    // Place and time are what was measured. The model never says them.
    let mut a = said(&v);
    if matches!(s.wants, Wants::Detail | Wants::Count | Wants::All) && v["seen"] == true {
        let read = if s.wants == Wants::Detail { told } else { counted };
        let (mut told, from) = read(store, sight, &question, &v["moment"])?;
        if let (None, Wants::All, true) = (&told, s.wants, v["maybe"] == false) {
            v["n"] = json!(1);
            told = Some("I know of one.".into());
        }
        a = match &told {
            None => format!("{a} I can't tell more from the pictures."),
            // Asked for the colour of a piano, a model names one, whatever it looks at.
            Some(told) if v["maybe"] == true => format!("{a} If that is it: {told}"),
            Some(told) => format!("{told} {a}"),
        };
        v["told"] = json!(told);
        v["told_from"] = json!(from);
    }
    // Where the robot was is measured. Where the thing was is worked out, and only known if the map has it.
    let id = v["moment"]["id"].as_u64().unwrap_or(0);
    let on: Vec<_> = things.iter().filter(|t| t.seen.iter().any(|s| s.0 == id)).collect();
    if let (true, [t]) = (v["seen"] == true, on.as_slice()) {
        if let Some(p) = t.at {
            v["place"] = json!(p.at);
            v["off"] = json!(p.off());
            if s.wants == Wants::Where {
                a = format!("It was at about {:.1}, {:.1} m, give or take {:.1}. {a}", p.at[0], p.at[1], p.off());
            }
        }
    }
    v["question"] = json!(question);
    v["which"] = json!(format!("{:?}", s.which).to_lowercase());
    v["wants"] = json!(format!("{:?}", s.wants).to_lowercase());
    v["answer"] = json!(a);
    Ok(v)
}

fn clock(time: f64) -> String {
    chrono::DateTime::from_timestamp_millis((time * 1e3) as i64).map(|t| t.with_timezone(&chrono::Local).format("%H:%M:%S").to_string()).unwrap_or_default()
}

fn said(v: &Value) -> String {
    let (what, looked, of) = (v["what"].as_str().unwrap_or(""), &v["looked"], &v["of"]);
    if v["seen"] != true {
        return format!("I don't remember seeing {what}. I opened the {looked} likeliest of {of} moments.");
    }
    let m = &v["moment"];
    let when = chrono::DateTime::from_timestamp_millis((m["time"].as_f64().unwrap_or(0.0) * 1e3) as i64).map(|t| t.with_timezone(&chrono::Local).format("%-d %b %Y, %H:%M:%S").to_string()).unwrap_or_default();
    let into = m["facts"]["t"].as_f64().map(|t| format!(", {t:.0} s into the recording")).unwrap_or_default();
    // Where the robot was. Where the thing was is not known from one picture.
    let place = m["place"].as_array().map(|p| format!(" I was at {:.1}, {:.1} m", p[0].as_f64().unwrap_or(0.0), p[1].as_f64().unwrap_or(0.0)) + &m["map"].as_str().map(|m| format!(" on the map \"{m}\"")).unwrap_or_default() + ".").unwrap_or_default();
    let saw = if v["maybe"] == true { "I may have seen" } else { "I saw" };
    format!("{saw} {what} on {when}{into}.{place} (moment {}, {:.0}% sure, {looked} {} opened)", m["id"], v["sure"].as_f64().unwrap_or(0.0) * 100.0, if looked == 1 { "picture" } else { "pictures" })
}

/// What to start: the language model, its picture part, and the model that finds pictures.
fn models(root: &Path, w: &With, largest: bool) -> R<(PathBuf, PathBuf, PathBuf)> {
    let folder = root.join("models");
    let inside = |d: &Path| -> Vec<PathBuf> { std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.path()).collect() };
    let eyes = |m: &Path| {
        let all = inside(m.parent()?);
        all.into_iter().find(|f| f.extension().is_some_and(|e| e == "gguf") && f.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().starts_with("mmproj")))
    };
    let (model, eyes) = match &w.model {
        Some(m) => (m.clone(), w.eyes.clone().or_else(|| eyes(m)).ok_or("name its picture part with --eyes")?),
        // The list begins with the largest.
        None => {
            let mut all = own::files(&folder);
            if !largest {
                all.reverse();
            }
            all.into_iter().map(|f| folder.join(f)).find_map(|m| eyes(&m).map(|e| (m, e))).ok_or("there is no model that can see in models/: put a Qwen3.5 .gguf file and its mmproj .gguf file in one folder there")?
        }
    };
    let is = |d: &PathBuf| d.join("model.safetensors").is_file() && d.join("tokenizer.model").is_file();
    let find = match &w.find {
        Some(f) => f.clone(),
        None => inside(&folder).into_iter().find(is).ok_or("there is no SigLIP2 model in models/: put the folder siglip2-base-patch16-224 there, or name it with --find")?,
    };
    Ok((model, eyes, find))
}

fn engine(root: &Path, w: &With, largest: bool) -> R<Engine> {
    let (model, eyes, find) = models(root, w, largest)?;
    let with = [("--eyes", eyes), ("--find", find)];
    let url = own::url_with(&model, &with, &AtomicBool::new(false)).map_err(|e| match e {
        Fail::Unreachable(w) | Fail::Refused(w) => w,
        Fail::Cancelled => "stopped".into(),
    })?;
    let name = model.file_stem().unwrap_or_default().to_string_lossy().to_string();
    Ok(Engine { name, url, agent: ureq::Agent::config_builder().http_status_as_error(false).max_redirects(0).build().into() })
}

pub fn run(root: &Path, cmd: Cmd) -> R<bool> {
    match cmd {
        Cmd::Things { name, all, json, memory } => {
            let mut t = map::things(&map::moments(&mut Store::open(&memory)?)?);
            t.retain(|t| (all || t.sure()) && name.as_ref().is_none_or(|n| map::kind(&t.name) == map::kind(&n.to_lowercase())));
            t.sort_by(|a, b| (&a.map, map::kind(&a.name), b.seen.len()).cmp(&(&b.map, map::kind(&b.name), a.seen.len())));
            for t in &t {
                let (first, last) = (t.seen[0].1, t.seen.last().unwrap().1);
                if json {
                    println!("{}", json!({ "name": t.name, "names": t.names.iter().collect::<std::collections::BTreeSet<_>>(), "colour": t.colour, "n": t.n, "map": t.map, "place": t.at.map(|a| a.at), "off": t.at.map(|a| a.off()), "first": first, "last": last, "moments": t.seen.iter().map(|s| s.0).collect::<Vec<_>>(), "boxes": t.seen.iter().map(|s| s.2).collect::<Vec<_>>() }));
                } else {
                    let at = t.at.map(|a| format!("at {:.1}, {:.1} m (give or take {:.1})", a.at[0], a.at[1], a.off())).unwrap_or_default();
                    println!("{:<28} {:<12} {} {at}, {} to {}, in {} pictures", t.name, t.colour, t.n, clock(first), clock(last), t.seen.len());
                }
            }
            Ok(!t.is_empty())
        }
        Cmd::Map { with } => {
            let mut store = Store::open(&with.memory)?;
            let e = engine(root, &with, true)?;
            map::build(&mut store, &e.name, |p| e.read(p, map::ASK, 320)).map(|_| true)
        }
        Cmd::Import { recording, with } => import(root, &recording, &with).map(|_| true),
        Cmd::Recall { what, first, last, looks, json, with } => {
            let mut store = Store::open(&with.memory)?;
            let mut e = engine(root, &with, false)?;
            let which = if first { Which::First } else if last { Which::Last } else { Which::Best };
            let mut one = |what: &str, which| -> R<bool> {
                let t = Instant::now();
                let mut v = recall(&mut store, &mut e, what, which, looks)?;
                v["ms"] = json!(t.elapsed().as_millis() as u64);
                if json { println!("{v}") } else { println!("{}", said(&v)) }
                Ok(v["seen"] == true)
            };
            // A line may say itself which one it wants.
            each(what, |l| match l.split_once('\t') {
                Some(("first", w)) => one(w, Which::First),
                Some(("last", w)) => one(w, Which::Last),
                Some(("best", w)) => one(w, Which::Best),
                _ => one(l, which),
            })
        }
        Cmd::Ask { question, looks, json, with } => {
            let mut store = Store::open(&with.memory)?;
            let mut e = engine(root, &with, false)?;
            let map = Map::of(&mut store)?;
            each(question, |q| {
                let t = Instant::now();
                let mut v = answer(&mut store, &mut e, &map, q, looks)?;
                v["ms"] = json!(t.elapsed().as_millis() as u64);
                if json { println!("{v}") } else { println!("{}", v["answer"].as_str().unwrap_or("")) }
                Ok(v["seen"] == true)
            })
        }
    }
}

/// Asks one question, or those on the lines of the input.
fn each(one: Option<String>, mut f: impl FnMut(&str) -> R<bool>) -> R<bool> {
    if let Some(q) = one {
        return f(&q);
    }
    for l in std::io::stdin().lock().lines().map_while(Result::ok).filter(|l| !l.trim().is_empty()) {
        f(&l)?;
    }
    Ok(true)
}

/// The recording is taken to have just ended.
fn import(root: &Path, recording: &Path, with: &With) -> R<()> {
    let at = recording.join("index.json");
    let all: Vec<Value> = std::fs::read(&at).map_err(|e| format!("{}: {e}", at.display())).and_then(|b| serde_json::from_slice(&b).map_err(|e| format!("{}: {e}", at.display())))?;
    let t = |v: &Value| v["t"].as_f64().ok_or("every entry of index.json needs its time `t`, in seconds");
    let end = all.iter().map(t).collect::<Result<Vec<_>, _>>()?.into_iter().fold(0.0, f64::max);
    let begin = chrono::Utc::now().timestamp() as f64 - end;
    let name = recording.canonicalize().ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string())).unwrap_or_default();
    let mut store = Store::open(&with.memory)?;
    let e = engine(root, with, false)?;
    let lens: Option<serde_json::Map<String, Value>> = std::fs::read(recording.join("camera.json")).ok().map(|b| serde_json::from_slice(&b).map_err(|e| format!("camera.json: {e}"))).transpose()?;
    let (begun, mut n) = (Instant::now(), 0);
    for v in &all {
        let Some(p) = v["picture"].as_str() else { continue };
        let p = BASE64_STANDARD.encode(std::fs::read(recording.join(p)).map_err(|e| format!("{p}: {e}"))?);
        let r = e.post("vectors", json!({ "pictures": [p] }))?;
        let mut facts = json!({ "t": t(v)?, "sharp": r["sharp"][0] });
        // Where the camera was and how it was turned, with what holds for every picture: its lens.
        if let (Some(c), Some(l)) = (v["camera"].as_object(), &lens) {
            facts["camera"] = json!(l.iter().chain(c).collect::<std::collections::BTreeMap<_, _>>());
        }
        let mut m = json!({ "do": "add", "time": begin + t(v)?, "map": name, "kind": "view", "facts": facts, "picture": p, "vector": r["pictures"][0], "vector_model": r["model"] });
        if let (Some(x), Some(y)) = (v["x"].as_f64(), v["y"].as_f64()) {
            m["place"] = json!([x, y, 0.0]);
        }
        store.ask(m)?;
        n += 1;
    }
    println!("{n} moments in {:.0} s", begun.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Says yes to pictures that hold the word; counts how often it looked.
    struct Words(usize);
    impl Sight for Words {
        fn words(&mut self, what: &str) -> R<(String, Vec<f32>)> {
            Ok(("test".into(), if what == "cup" { vec![1.0, 0.0] } else { vec![0.0, 1.0] }))
        }
        fn look(&mut self, picture: &str, what: &str) -> R<f64> {
            self.0 += 1;
            let p = String::from_utf8(BASE64_STANDARD.decode(picture).unwrap()).unwrap();
            Ok(if p.contains(what) { 0.9 } else { 0.1 })
        }
        fn search(&mut self, question: &str) -> R<Option<Search>> {
            let what = if question.contains("cup") { "cup" } else { "piano" };
            let wants = if question.contains("did you see") { Wants::All } else if question.starts_with("How many") { Wants::Count } else { Wants::Detail };
            Ok((question != "Why?").then(|| Search { what: what.into(), which: Which::First, wants }))
        }
        fn tell(&mut self, picture: &str, _: &str) -> R<String> {
            Ok(format!("It is in {}.", String::from_utf8(BASE64_STANDARD.decode(picture).unwrap()).unwrap()))
        }
        fn named(&mut self, what: &str, names: &[String]) -> R<Vec<String>> {
            Ok(names.iter().filter(|n| *n == what).cloned().collect())
        }
        fn count(&mut self, picture: &str, _: &str) -> R<Option<u64>> {
            Ok(String::from_utf8(BASE64_STANDARD.decode(picture).unwrap()).unwrap().split(' ').find_map(|n| n.parse().ok()))
        }
    }

    #[test]
    fn nothing_is_believed_before_it_was_looked_at() {
        let d = std::env::temp_dir().join(format!("geas-recall-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let Ok(mut s) = Store::open(&d) else {
            // Its own workspace builds it; without it there is nothing to test here.
            eprintln!("skipped: geas-memory is not built");
            return;
        };
        let t0 = 1.8e9;
        // A cup comes into view at 10 and leaves at 14, and is there again from 40 to 42. At 20 something looks like it.
        for t in 0..60 {
            let cup = (10..=14).contains(&t) || (40..=42).contains(&t);
            let like = if cup { 0.9 } else if t == 20 { 1.0 } else { 0.1 };
            let p = BASE64_STANDARD.encode(if cup { "cup" } else { "shelf" });
            s.ask(json!({ "do": "add", "time": t0 + t as f64, "map": "room", "vector": [like, 1.0 - like], "vector_model": "test", "picture": p })).unwrap();
        }
        let mut w = Words(0);
        let mut at = |what: &str, which| {
            let v = recall(&mut s, &mut w, what, which, 6).unwrap();
            assert!(v["looked"].as_u64().unwrap() <= 6 + FOLLOW as u64);
            v["seen"].as_bool().unwrap().then(|| (v["moment"]["time"].as_f64().unwrap() - t0) as i64)
        };
        assert_eq!(at("cup", Which::First), Some(10));
        assert_eq!(at("cup", Which::Last), Some(42));
        assert!(matches!(at("cup", Which::Best), Some(10..=14 | 40..=42)));
        assert_eq!(at("piano", Which::Best), None);
        assert!(w.0 > 0);
        // Very sure at once: no need to open more.
        assert_eq!(recall(&mut s, &mut w, "cup", Which::Best, 6).unwrap()["looked"], 2);
        assert!(recall(&mut s, &mut w, "  ", Which::Best, 6).is_err());
        assert!(said(&json!({ "seen": true, "maybe": true, "what": "a bed", "moment": { "time": t0 } })).starts_with("I may have seen a bed on"));
        let none = Map { things: Vec::new(), moments: Default::default() };
        // A whole question: told from the picture that was found, and never told when nothing was.
        let v = answer(&mut s, &mut w, &none, "What colour was the cup?", 6).unwrap();
        assert!(v["answer"].as_str().unwrap().starts_with("It is in cup. I saw cup on"), "{v}");
        let v = answer(&mut s, &mut w, &none, "What colour was the piano?", 6).unwrap();
        assert!(v["told"].is_null() && v["answer"].as_str().unwrap().starts_with("I don't remember seeing piano"));
        assert!(answer(&mut s, &mut w, &none, "Why?", 6).unwrap()["answer"].as_str().unwrap().starts_with("I could not turn"));
        // Two pictures of one moment: the sharp one is opened, although the other fits a little better.
        for (t, like, sharp, p) in [(100.0, 0.99, 5.0, "blur"), (100.5, 0.97, 50.0, "cup sharp"), (101.5, 0.3, 90.0, "wall")] {
            s.ask(json!({ "do": "add", "time": t0 + t, "map": "room", "vector": [like, 1.0 - like], "vector_model": "test", "facts": { "sharp": sharp }, "picture": BASE64_STANDARD.encode(p) })).unwrap();
        }
        assert_eq!(recall(&mut s, &mut w, "cup", Which::Last, 6).unwrap()["moment"]["time"], json!(t0 + 100.5));
        // A number counts once two pictures of the moment give the same.
        drop(s);
        for (at, pictures, want) in [(0.0, ["cup 9", "cup 7", "cup 7"], "I counted 7, in two pictures. I saw"), (100.0, ["cup 9", "cup 7", "cup"], "I am not sure how many. I counted 9 and 7, in different")] {
            std::fs::remove_dir_all(&d).unwrap();
            let mut s = Store::open(&d).unwrap();
            for (k, p) in pictures.into_iter().enumerate() {
                let sharp = 9.0 - k as f64;
                s.ask(json!({ "do": "add", "time": t0 + at + k as f64, "vector": [1.0, 0.0], "vector_model": "test", "facts": { "sharp": sharp }, "picture": BASE64_STANDARD.encode(p) })).unwrap();
            }
            let v = answer(&mut s, &mut w, &none, "How many dots had the cup?", 6).unwrap();
            assert!(v["answer"].as_str().unwrap().starts_with(want), "{v}");
        }
        // Cups in two rooms, and something that is called a cup and is none: counted from the map, each looked at.
        std::fs::remove_dir_all(&d).unwrap();
        let mut s = Store::open(&d).unwrap();
        let cam = |x: f64| json!({ "at": [x, 0.0, 0.3], "turn": [-0.5, 0.5, -0.5, 0.5], "f": [800, 800], "c": [640, 360], "size": [1280, 720] });
        for (k, (x, p)) in [(0.0, "cup"), (0.1, "cup"), (20.0, "cup"), (20.1, "cup"), (40.0, "bowl"), (40.1, "bowl")].into_iter().enumerate() {
            let id = s.ask(json!({ "do": "add", "time": t0 + 10.0 * k as f64, "map": "room", "vector": [1.0, 0.0], "vector_model": "test", "facts": { "camera": cam(x), "sharp": 1.0 }, "picture": BASE64_STANDARD.encode(p) })).unwrap()["id"].clone();
            s.ask(json!({ "do": "note", "id": id, "note": { "things": [{ "name": "cup", "colour": "red", "at": [480, 400, 520, 800], "n": 1 }] } })).unwrap();
        }
        let m = Map::of(&mut s).unwrap();
        assert_eq!(m.things.len(), 3);
        let v = answer(&mut s, &mut w, &m, "How many cups did you see?", 6).unwrap();
        assert_eq!((&v["n"], v["places"].as_array().unwrap().len()), (&json!(2), 2), "{v}");
        drop(s);
        std::fs::remove_dir_all(d).unwrap();
    }
}
