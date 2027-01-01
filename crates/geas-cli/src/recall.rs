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

use crate::operate::{llm::Fail, own};

type R<T> = Result<T, String>;

/// Pictures of one moment count once: this many seconds apart, they show much the same.
const SAME: f64 = 3.0;
/// From here on it says that it saw the thing. One half: more likely than not.
const SURE: f64 = 0.5;
/// From here on it says so without "may", and looks no further.
const VERY: f64 = 0.9;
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
}

pub struct Engine {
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
    for m in found.as_array().into_iter().flatten().filter(|m| m["picture_bytes"].as_u64() > Some(0)) {
        if tried.len() < looks && tried.iter().all(|t| (time(t) - time(m)).abs() > SAME || t["map"] != m["map"]) {
            tried.push(m.clone());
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
fn models(root: &Path, w: &With) -> R<(PathBuf, PathBuf, PathBuf)> {
    let folder = root.join("models");
    let inside = |d: &Path| -> Vec<PathBuf> { std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.path()).collect() };
    let eyes = |m: &Path| {
        let all = inside(m.parent()?);
        all.into_iter().find(|f| f.extension().is_some_and(|e| e == "gguf") && f.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().starts_with("mmproj")))
    };
    let (model, eyes) = match &w.model {
        Some(m) => (m.clone(), w.eyes.clone().or_else(|| eyes(m)).ok_or("name its picture part with --eyes")?),
        // The list begins with the largest.
        None => own::files(&folder).into_iter().rev().map(|f| folder.join(f)).find_map(|m| eyes(&m).map(|e| (m, e))).ok_or("there is no model that can see in models/: put a Qwen3.5 .gguf file and its mmproj .gguf file in one folder there")?,
    };
    let is = |d: &PathBuf| d.join("model.safetensors").is_file() && d.join("tokenizer.model").is_file();
    let find = match &w.find {
        Some(f) => f.clone(),
        None => inside(&folder).into_iter().find(is).ok_or("there is no SigLIP2 model in models/: put the folder siglip2-base-patch16-224 there, or name it with --find")?,
    };
    Ok((model, eyes, find))
}

fn engine(root: &Path, w: &With) -> R<Engine> {
    let (model, eyes, find) = models(root, w)?;
    let with = [("--eyes", eyes), ("--find", find)];
    let url = own::url_with(&model, &with, &AtomicBool::new(false)).map_err(|e| match e {
        Fail::Unreachable(w) | Fail::Refused(w) => w,
        Fail::Cancelled => "stopped".into(),
    })?;
    Ok(Engine { url, agent: ureq::Agent::config_builder().http_status_as_error(false).max_redirects(0).build().into() })
}

pub fn run(root: &Path, cmd: Cmd) -> R<bool> {
    match cmd {
        Cmd::Import { recording, with } => import(root, &recording, &with).map(|_| true),
        Cmd::Recall { what, first, last, looks, json, with } => {
            let mut store = Store::open(&with.memory)?;
            let mut e = engine(root, &with)?;
            let which = if first { Which::First } else if last { Which::Last } else { Which::Best };
            let mut one = |what: &str, which| -> R<bool> {
                let t = Instant::now();
                let mut v = recall(&mut store, &mut e, what, which, looks)?;
                v["ms"] = json!(t.elapsed().as_millis() as u64);
                if json { println!("{v}") } else { println!("{}", said(&v)) }
                Ok(v["seen"] == true)
            };
            if let Some(w) = what {
                return one(&w, which);
            }
            for l in std::io::stdin().lock().lines().map_while(Result::ok).filter(|l| !l.trim().is_empty()) {
                // A line may say itself which one it wants.
                let (w, which) = match l.split_once('\t') {
                    Some(("first", w)) => (w, Which::First),
                    Some(("last", w)) => (w, Which::Last),
                    Some(("best", w)) => (w, Which::Best),
                    _ => (l.as_str(), which),
                };
                one(w, which)?;
            }
            Ok(true)
        }
    }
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
    let e = engine(root, with)?;
    let (begun, mut n) = (Instant::now(), 0);
    for v in &all {
        let Some(p) = v["picture"].as_str() else { continue };
        let p = BASE64_STANDARD.encode(std::fs::read(recording.join(p)).map_err(|e| format!("{p}: {e}"))?);
        let (model, vector) = e.vector("pictures", &p)?;
        let mut m = json!({ "do": "add", "time": begin + t(v)?, "map": name, "kind": "view", "facts": { "t": t(v)? }, "picture": p, "vector": vector, "vector_model": model });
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
        drop(s);
        std::fs::remove_dir_all(d).unwrap();
    }
}
