// SPDX-License-Identifier: Apache-2.0
//! A group as a folder: `moments.jsonl`, one line for each moment with its vector, and the pictures as files.

use std::fs;
use std::path::Path;

use base64::{prelude::BASE64_STANDARD, Engine};
use serde::{Deserialize, Serialize};

use crate::files::{half, put, settle, Files};
use crate::{During, Error, Moment, Result, Whole};

pub(crate) struct Plain;

#[derive(Serialize, Deserialize)]
struct Line {
    #[serde(flatten)]
    moment: Moment,
    /// Numbers of 4 bytes, little-endian, in base64.
    #[serde(skip_serializing_if = "Option::is_none")]
    vector: Option<String>,
    picture: Option<String>,
}

fn ending(p: &[u8]) -> &'static str {
    match p {
        [0xff, 0xd8, ..] => "jpg",
        [0x89, b'P', b'N', b'G', ..] => "png",
        _ => "bin",
    }
}
fn lines(group: &[Whole], picture: impl Fn(&Whole) -> Option<String>) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for w in group {
        let vector = w.vector.as_ref().map(|v| BASE64_STANDARD.encode(v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()));
        serde_json::to_writer(&mut out, &Line { moment: w.moment.clone(), vector, picture: picture(w) }).during("could not write a moment")?;
        out.push(b'\n');
    }
    Ok(out)
}
fn read(at: &Path) -> Result<Vec<Line>> {
    let what = format!("could not read {}", at.display());
    let t = fs::read_to_string(at.join("moments.jsonl")).during(&what)?;
    t.lines().map(|l| serde_json::from_str(l).during(&what)).collect()
}
fn named(w: &Whole) -> Option<String> {
    w.picture.as_ref().map(|p| format!("{}.{}", w.moment.id, ending(p)))
}

impl Files for Plain {
    fn ending(&self) -> &'static str {
        "moments"
    }
    fn write(&self, at: &Path, group: &[Whole], _: &str) -> Result<()> {
        let h = half(at);
        let what = format!("could not write {}", at.display());
        if h.exists() {
            fs::remove_dir_all(&h).during(&what)?;
        }
        fs::create_dir(&h).during(&what)?;
        for w in group {
            if let (Some(n), Some(p)) = (named(w), &w.picture) {
                let f = h.join(n);
                fs::write(&f, p).during(&what)?;
                fs::File::open(&f).and_then(|f| f.sync_all()).during(&what)?;
            }
        }
        put(&h.join("moments.jsonl"), &lines(group, named)?)?;
        fs::rename(&h, at).during(&what)?;
        settle(at.parent().unwrap_or(Path::new(".")))
    }
    fn index(&self, at: &Path) -> Result<Vec<Whole>> {
        let l = read(at)?;
        // A picture that no line names was being forgotten when the power went.
        for f in fs::read_dir(at).during("could not read the memory")?.flatten() {
            let n = f.file_name().to_string_lossy().to_string();
            if n != "moments.jsonl" && !l.iter().any(|l| l.picture.as_deref() == Some(&n)) {
                fs::remove_file(f.path()).during("could not delete a forgotten picture")?;
            }
        }
        l.into_iter()
            .map(|l| {
                let vector = match l.vector {
                    None => None,
                    Some(v) => {
                        let b = BASE64_STANDARD.decode(v).ok().filter(|b| b.len() % 4 == 0).ok_or_else(|| Error(format!("{} is damaged", at.display())))?;
                        Some(b.as_chunks().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
                    }
                };
                Ok(Whole { moment: l.moment, vector, picture: None })
            })
            .collect()
    }
    fn picture(&self, at: &Path, _: usize, id: u64) -> Result<Option<Vec<u8>>> {
        for e in ["jpg", "png", "bin"] {
            match fs::read(at.join(format!("{id}.{e}"))) {
                Ok(p) => return Ok(Some(p)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e).during("could not read the picture"),
            }
        }
        Ok(None)
    }
    fn replace(&self, at: &Path, keep: &[Whole], _: &str) -> Result<()> {
        put(&at.join("moments.jsonl"), &lines(keep, named)?)?;
        // Reading it deletes every picture that is no longer named.
        self.index(at)?;
        settle(at)
    }
    fn remove(&self, at: &Path) -> Result<()> {
        // Under the other name first: after a crash halfway it is thrown away, not read.
        let h = half(at);
        fs::rename(at, &h).and_then(|_| fs::remove_dir_all(&h)).during("could not delete forgotten moments")?;
        settle(at.parent().unwrap_or(Path::new(".")))
    }
}
