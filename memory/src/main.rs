// SPDX-License-Identifier: Apache-2.0
//! `geas-memory FOLDER [--plain]`: one memory, for a program in any language.
//!
//! It reads one request in JSON from each line of its input and answers each with one line. It opens no port,
//! and ends when its input closes. See README.md for the requests.

use std::io::{BufRead, Read, Write};

use base64::{prelude::BASE64_STANDARD, Engine};
use geas_memory::{Error, Kind, Look, Memory, Moment, Result};
use serde::Deserialize;
use serde_json::{json, Value};

/// The longest request: a 32 MB picture in base64, and room for the rest.
const LONGEST: u64 = 48 << 20;

#[derive(Deserialize)]
#[serde(tag = "do", rename_all = "lowercase", deny_unknown_fields)]
enum Ask {
    Add(Box<Add>),
    Recall(Box<Look>),
    Picture { id: u64, to: Option<String> },
    Note { id: u64, note: Value },
    Forget(Forget),
    Tidy {},
    Stats {},
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Add {
    #[serde(default)]
    time: f64,
    place: Option<[f64; 3]>,
    #[serde(default)]
    map: String,
    #[serde(default)]
    kind: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    checked: bool,
    #[serde(default)]
    facts: Value,
    vector: Option<Vec<f32>>,
    vector_model: Option<String>,
    /// In base64, or the name of a file.
    picture: Option<String>,
    picture_file: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Forget {
    ids: Option<Vec<u64>>,
    before: Option<f64>,
    #[serde(default)]
    everything: bool,
}

fn answer(m: &mut Memory, line: &[u8]) -> Result<Value> {
    let bad = |e: &dyn std::fmt::Display| Error(format!("not understood: {e}"));
    Ok(match serde_json::from_slice(line).map_err(|e| bad(&e))? {
        Ask::Add(a) => {
            let picture = match (a.picture, a.picture_file) {
                (Some(_), Some(_)) => return Err(Error("give either `picture` or `picture_file`".into())),
                (Some(p), None) => Some(BASE64_STANDARD.decode(p).map_err(|_| Error("`picture` is not base64".into()))?),
                (None, Some(f)) => Some(std::fs::read(&f).map_err(|e| Error(format!("could not read {f}: {e}")))?),
                (None, None) => None,
            };
            let vector = match (&a.vector_model, a.vector) {
                (Some(n), Some(v)) => Some((n.as_str(), v)),
                (None, None) => None,
                _ => return Err(Error("`vector` and `vector_model` belong together".into())),
            };
            let moment = Moment { time: a.time, place: a.place, map: a.map, kind: a.kind, text: a.text, checked: a.checked, facts: a.facts, ..Moment::default() };
            json!({ "id": m.add(moment, vector, picture)? })
        }
        Ask::Recall(l) => json!({ "found": m.recall(&l)? }),
        Ask::Picture { id, to } => match (m.picture(id)?, to) {
            (None, _) => json!({ "bytes": 0 }),
            (Some(p), None) => json!({ "bytes": p.len(), "picture": BASE64_STANDARD.encode(p) }),
            (Some(p), Some(f)) => {
                std::fs::write(&f, &p).map_err(|e| Error(format!("could not write {f}: {e}")))?;
                json!({ "bytes": p.len(), "file": f })
            }
        },
        Ask::Note { id, note } => {
            m.note(id, note)?;
            json!({})
        }
        Ask::Forget(f) => json!({ "forgotten": match (f.ids, f.before, f.everything) {
            (Some(i), None, false) => m.forget(&i)?,
            (None, Some(t), false) => m.forget_before(t)?,
            (None, None, true) => m.forget_everything()?,
            _ => return Err(Error("say one of `ids`, `before` or `everything`".into())),
        }}),
        Ask::Tidy {} => {
            m.tidy()?;
            json!({})
        }
        Ask::Stats {} => serde_json::to_value(m.stats()).map_err(|e| bad(&e))?,
    })
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let plain = a.iter().any(|x| x == "--plain");
    let (Some(folder), true) = (a.iter().find(|x| !x.starts_with('-')), a.iter().all(|x| !x.starts_with('-') || x == "--plain") && a.len() == 1 + usize::from(plain)) else {
        eprintln!("usage: geas-memory FOLDER [--plain]");
        std::process::exit(2);
    };
    let kind = if plain || cfg!(not(feature = "lance")) { Kind::Plain } else { Kind::Lance };
    let mut m = Memory::open(folder, kind).unwrap_or_else(|e| {
        eprintln!("geas-memory: {e}");
        std::process::exit(1);
    });
    let (mut from, mut to) = (std::io::stdin().lock(), std::io::stdout().lock());
    let mut line = Vec::new();
    loop {
        line.clear();
        match from.by_ref().take(LONGEST).read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let whole = line.last() == Some(&b'\n') || (line.len() as u64) < LONGEST;
        let r = if whole {
            answer(&mut m, &line)
        } else {
            // Skip the rest of it, so that the next answer belongs to the next request.
            while line.last() != Some(&b'\n') {
                line.clear();
                if !matches!(from.by_ref().take(1 << 20).read_until(b'\n', &mut line), Ok(1..)) {
                    return;
                }
            }
            Err(Error("the request is too long".into()))
        };
        let r = match r {
            Ok(mut v) => {
                v["ok"] = true.into();
                v
            }
            Err(e) => json!({ "ok": false, "why": e.0 }),
        };
        if writeln!(to, "{r}").and_then(|_| to.flush()).is_err() {
            return;
        }
    }
}
