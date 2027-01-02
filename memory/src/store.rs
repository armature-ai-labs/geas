// SPDX-License-Identifier: Apache-2.0
//! The memory itself: the journal, the groups, and what is known of every moment, ready to search.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::files::{self, half, put, settle, Files, Kind};
use crate::journal::Journal;
use crate::{err, During, Moment, Result, Whole};

/// Moments in a group.
const GROUP: usize = 64;
const LARGEST_PICTURE: usize = 32 << 20;
const LARGEST_TEXT: usize = 64 << 10;
/// Memories written by later versions are refused, not guessed at.
const VERSION: u32 = 1;

/// `memory.json`, what holds for the whole memory.
#[derive(Clone, Serialize, Deserialize)]
struct About {
    version: u32,
    files: Kind,
    /// The model that made the vectors. Vectors of two models cannot be compared, so a memory has one.
    vector_model: Option<String>,
    vector_size: Option<usize>,
}

struct Group {
    at: PathBuf,
    ids: Vec<u64>,
}

/// What to look for. Empty means everything, newest first.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Look {
    /// Closest to this vector first.
    pub vector: Option<Vec<f32>>,
    /// Most of these words first. Moments with none of them are left out.
    pub words: Option<String>,
    /// Only places at most `within` metres from here, on the map `map`.
    pub near: Option<[f64; 3]>,
    pub within: Option<f64>,
    pub map: Option<String>,
    pub since: Option<f64>,
    pub until: Option<f64>,
    pub kind: Option<String>,
    /// How many, 5 if not said.
    pub limit: Option<usize>,
}

/// One moment that was found. `score` says how close it is to what was asked, not whether it is right.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Hit {
    pub score: f32,
    #[serde(flatten)]
    pub moment: Moment,
    /// What was noted about it later.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<serde_json::Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Stats {
    pub moments: usize,
    pub in_journal: usize,
    pub groups: usize,
    pub bytes: u64,
    pub files: Kind,
    pub vector_model: Option<String>,
    pub vector_size: Option<usize>,
    /// Files and moments that could not be read. They are left where they are.
    pub damaged: Vec<String>,
}

pub struct Memory {
    top: PathBuf,
    about: About,
    files: Box<dyn Files>,
    journal: Journal,
    /// What is in the journal, pictures and all. At most one group.
    fresh: Vec<Whole>,
    groups: Vec<Group>,
    /// By number. `vectors` holds the same rows, each of length 1, or zeros where there is none.
    known: Vec<Moment>,
    vectors: Vec<f32>,
    damaged: Vec<String>,
    /// What was noted about a moment after it was stored, by its number. In `notes.jsonl`, one on a line; a later line counts.
    notes: BTreeMap<u64, serde_json::Value>,
    last: u64,
    /// Held as long as the memory is open: one program at a time.
    _lock: File,
}

fn day(time: f64) -> String {
    // Days since 1970 to a date: Howard Hinnant's civil_from_days.
    let z = (time / 86_400.0).floor() as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{:04}-{m:02}-{:02}", yoe + era * 400 + i64::from(m <= 2), doy - (153 * mp + 2) / 5 + 1)
}
fn words(t: &str) -> HashSet<String> {
    t.split(|c: char| c.is_whitespace() || c.is_ascii_punctuation()).filter(|w| !w.is_empty()).map(str::to_lowercase).collect()
}
fn unit(v: &[f32], out: &mut Vec<f32>) {
    let l = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    out.extend(v.iter().map(|x| x / l));
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (mut s, (a, x), (b, y)) = ([0f32; 16], a.as_chunks::<16>(), b.as_chunks::<16>());
    for (a, b) in a.iter().zip(b) {
        for k in 0..16 {
            s[k] += a[k] * b[k];
        }
    }
    s.iter().sum::<f32>() + x.iter().zip(y).map(|(a, b)| a * b).sum::<f32>()
}
fn size(at: &Path) -> u64 {
    match at.metadata() {
        Ok(m) if m.is_dir() => fs::read_dir(at).into_iter().flatten().flatten().map(|f| size(&f.path())).sum(),
        Ok(m) => m.len(),
        Err(_) => 0,
    }
}
fn clear_half(folder: &Path) -> Result<()> {
    for f in fs::read_dir(folder).during("could not read the memory")?.flatten() {
        // Lance writes `name#1` before it gives a file its name.
        let n = f.file_name().to_string_lossy().to_string();
        if n.ends_with(".half") || n.contains(".half#") {
            let p = f.path();
            if p.is_dir() { fs::remove_dir_all(p) } else { fs::remove_file(p) }.during("could not clear what was half written")?;
        }
    }
    Ok(())
}

impl Memory {
    /// Opens the memory in `folder`, or starts one there. `kind` only matters for a new one.
    pub fn open(folder: impl AsRef<Path>, kind: Kind) -> Result<Memory> {
        Memory::open_with(folder, kind, true)
    }
    /// As `open`. With `sure` false the computer may keep the last few moments to itself for some seconds:
    /// faster, and a crash of the program still loses nothing, but a power cut can.
    pub fn open_with(folder: impl AsRef<Path>, kind: Kind, sure: bool) -> Result<Memory> {
        let top = std::path::absolute(folder).during("could not find the folder")?;
        let all = top.join("moments");
        if !top.join("memory.json").exists() && top.read_dir().is_ok_and(|mut d| d.any(|f| f.is_ok_and(|f| !matches!(f.file_name().to_str(), Some("lock" | "moments" | "memory.json.half"))))) {
            return err(format!("{} has other things in it. Choose an empty folder for a memory", top.display()));
        }
        fs::create_dir_all(&all).during("could not make the memory")?;
        // Without "..", which Lance's own paths do not know.
        let top = top.canonicalize().during("could not find the folder")?;
        let all = top.join("moments");
        // Pictures of somebody's home: for this person only.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&top, fs::Permissions::from_mode(0o700)).during("could not make the memory private")?;
        }
        let lock = File::options().create(true).truncate(false).write(true).open(top.join("lock")).during("could not open the memory")?;
        match lock.try_lock() {
            Err(TryLockError::WouldBlock) => return err("another program has this memory open"),
            Err(TryLockError::Error(e)) => return Err(e).during("could not open the memory"),
            Ok(()) => {}
        }
        clear_half(&top)?;
        let j = top.join("memory.json");
        let about: About = if j.exists() {
            let v: serde_json::Value = serde_json::from_slice(&fs::read(&j).during("could not read memory.json")?).during("memory.json is damaged")?;
            if v["version"].as_u64() > Some(VERSION.into()) {
                return err("this memory was made by a newer version");
            }
            serde_json::from_value(v).during("memory.json is damaged")?
        } else {
            let a = About { version: VERSION, files: kind, vector_model: None, vector_size: None };
            files::of(kind)?;
            put(&j, &serde_json::to_vec_pretty(&a).during("could not write memory.json")?)?;
            a
        };
        let files = files::of(about.files)?;
        let (mut groups, mut rows, mut damaged) = (Vec::new(), Vec::new(), Vec::new());
        for d in fs::read_dir(&all).during("could not read the memory")?.flatten().filter(|d| d.path().is_dir()) {
            clear_half(&d.path())?;
            for f in fs::read_dir(d.path()).during("could not read the memory")?.flatten() {
                let at = f.path();
                if at.extension().is_none_or(|e| e != files.ending()) {
                    continue;
                }
                match files.index(&at) {
                    Ok(r) if r.iter().all(|w| w.vector.is_none() || w.vector.as_ref().map(Vec::len) == about.vector_size) => {
                        groups.push(Group { at, ids: r.iter().map(|w| w.moment.id).collect() });
                        rows.extend(r);
                    }
                    Ok(_) => damaged.push(format!("{}: its vectors do not fit this memory", at.display())),
                    Err(e) => damaged.push(e.0),
                }
            }
        }
        let (mut journal, mut fresh, bad) = Journal::open(&top.join("newest.journal"), sure)?;
        if bad > 0 {
            damaged.push(format!("{bad} of the newest moments"));
        }
        // It stopped after the group was written and before the journal was emptied.
        let have: HashSet<u64> = rows.iter().map(|w| w.moment.id).collect();
        if fresh.iter().any(|w| have.contains(&w.moment.id)) {
            fresh.retain(|w| !have.contains(&w.moment.id));
            journal.rewrite(&fresh)?;
        }
        rows.extend(fresh.iter().map(|w| Whole { picture: None, ..w.clone() }));
        rows.sort_by_key(|w| w.moment.id);
        let mut m = Memory {
            top,
            about,
            files,
            journal,
            fresh,
            groups,
            known: Vec::with_capacity(rows.len()),
            vectors: Vec::new(),
            damaged,
            notes: BTreeMap::new(),
            last: rows.last().map_or(0, |w| w.moment.id),
            _lock: lock,
        };
        m.vectors.reserve(rows.len() * m.about.vector_size.unwrap_or(0));
        for w in rows {
            m.learn(w.moment, w.vector.as_deref());
        }
        m.open_notes()?;
        Ok(m)
    }

    fn open_notes(&mut self) -> Result<()> {
        let at = self.top.join("notes.jsonl");
        if !at.exists() {
            return Ok(());
        }
        let all = fs::read(&at).during("could not read the notes")?;
        let mut whole = all.is_empty() || all.ends_with(b"\n");
        for l in all.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
            match serde_json::from_slice(l) {
                Ok((id, n)) => {
                    self.notes.insert(id, n);
                }
                // The line it was writing when it stopped.
                Err(_) => whole = false,
            }
        }
        // A note without its moment is only kept while a damaged file may still have that moment.
        let n = self.notes.len();
        if self.damaged.is_empty() {
            self.notes.retain(|id, _| self.known.binary_search_by_key(id, |m| m.id).is_ok());
        }
        if !whole || self.notes.len() < n {
            self.put_notes(&self.notes)
        } else {
            Ok(())
        }
    }
    fn put_notes(&self, notes: &BTreeMap<u64, serde_json::Value>) -> Result<()> {
        let mut b = Vec::new();
        for n in notes {
            serde_json::to_writer(&mut b, &n).during("could not write the notes")?;
            b.push(b'\n');
        }
        put(&self.top.join("notes.jsonl"), &b)
    }
    fn drop_notes(&mut self, gone: impl Fn(u64) -> bool) -> Result<()> {
        let keep: BTreeMap<_, _> = self.notes.iter().filter(|(id, _)| !gone(**id)).map(|(id, n)| (*id, n.clone())).collect();
        if keep.len() < self.notes.len() {
            // The file first: if that fails, they are still known here, and go when it is tried again.
            self.put_notes(&keep)?;
            self.notes = keep;
        }
        Ok(())
    }

    /// Notes something about a stored moment, such as what is in its picture, in place of what was noted before. It
    /// comes back with the moment in `recall`, and is forgotten with it.
    pub fn note(&mut self, id: u64, note: serde_json::Value) -> Result<()> {
        if self.known.binary_search_by_key(&id, |m| m.id).is_err() {
            return err("there is no such moment");
        }
        let mut b = serde_json::to_vec(&(id, &note)).during("could not write the note")?;
        if b.len() > LARGEST_TEXT {
            return err("the note is too long: 64 KB at most");
        }
        b.push(b'\n');
        // At the end, so that a note costs the same however many there are. In one write; what is cut off is dropped when it opens.
        let what = "could not write the note";
        let at = self.top.join("notes.jsonl");
        let new = !at.exists();
        let mut f = File::options().create(true).append(true).open(at).during(what)?;
        let end = f.metadata().during(what)?.len();
        if let Err(e) = f.write_all(&b).and_then(|_| f.sync_data()) {
            // Not half a line, which would spoil the next one.
            let _ = f.set_len(end);
            return Err(e).during(what);
        }
        if new {
            settle(&self.top)?;
        }
        self.notes.insert(id, note);
        Ok(())
    }

    fn learn(&mut self, m: Moment, v: Option<&[f32]>) {
        let n = self.about.vector_size.unwrap_or(0);
        // The first vector of a memory can come after moments without one.
        self.vectors.resize(self.known.len() * n, 0.0);
        match v {
            Some(v) => unit(v, &mut self.vectors),
            None => self.vectors.resize(self.vectors.len() + n, 0.0),
        }
        self.known.push(m);
    }

    /// Stores a moment and gives its number. `vector` comes with the name of the model that made it.
    /// `moment.id` and `moment.picture_bytes` are ignored; a `time` of 0 means now.
    pub fn add(&mut self, mut moment: Moment, vector: Option<(&str, Vec<f32>)>, picture: Option<Vec<u8>>) -> Result<u64> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        if moment.time == 0.0 {
            moment.time = now;
        }
        // To the year 9999, so that a day always has a sensible name.
        if !(0.0..253_402_300_800.0).contains(&moment.time) {
            return err("the time must be in seconds since 1970");
        }
        if moment.place.is_some_and(|p| p.iter().any(|x| !x.is_finite())) {
            return err("the place must be three numbers, in metres");
        }
        if moment.text.len() + moment.map.len() + moment.kind.len() + if moment.facts.is_null() { 0 } else { moment.facts.to_string().len() } > LARGEST_TEXT {
            return err("the text is too long: 64 KB at most");
        }
        if picture.as_ref().is_some_and(|p| p.is_empty() || p.len() > LARGEST_PICTURE) {
            return err("the picture is empty or larger than 32 MB");
        }
        if let Some((model, v)) = &vector {
            if v.is_empty() || v.len() > 65_536 || !v.iter().all(|x| x.is_finite()) || !v.iter().map(|x| x * x).sum::<f32>().is_normal() {
                return err("the vector is empty, zero or has something in it that is not a number");
            }
            self.fits(Some(model), v.len())?;
            if self.about.vector_size.is_none() {
                let a = About { vector_model: Some(model.to_string()), vector_size: Some(v.len()), ..self.about.clone() };
                put(&self.top.join("memory.json"), &serde_json::to_vec_pretty(&a).during("could not write memory.json")?)?;
                self.about = a;
            }
        }
        // The full journal becomes a group before the next moment is added, so a failure there loses nothing.
        if self.fresh.len() >= GROUP || self.fresh.first().is_some_and(|f| day(f.moment.time) != day(moment.time)) {
            self.tidy()?;
        }
        // From the clock, so that a number is not used again even after the newest moment was forgotten.
        moment.picture_bytes = picture.as_ref().map_or(0, |p| p.len() as u64);
        moment.id = ((now * 1e6) as u64).max(self.last + 1);
        let w = Whole { moment: moment.clone(), vector: vector.map(|v| v.1), picture };
        self.journal.add(&w)?;
        self.last = moment.id;
        self.learn(moment, w.vector.as_deref());
        self.fresh.push(w);
        Ok(self.last)
    }

    fn fits(&self, model: Option<&str>, n: usize) -> Result<()> {
        let (m, s) = (self.about.vector_model.as_deref(), self.about.vector_size);
        if model.is_some() && m.is_some() && model != m {
            return err(format!("this memory's vectors were made by {}, and these by {}. They cannot be compared", m.unwrap_or_default(), model.unwrap_or_default()));
        }
        if s.is_some_and(|s| s != n) {
            return err(format!("this memory's vectors have {} numbers, and this one {n}", s.unwrap_or_default()));
        }
        Ok(())
    }

    /// Makes a group of what is in the journal now. It happens by itself; call it before copying the folder.
    pub fn tidy(&mut self) -> Result<()> {
        let Some(f) = self.fresh.first() else { return Ok(()) };
        let d = self.top.join("moments").join(day(f.moment.time));
        if !d.exists() {
            fs::create_dir(&d).during("could not make a folder for the day")?;
            settle(&self.top.join("moments"))?;
        }
        // Written already if only emptying the journal failed the last time.
        if !self.groups.iter().any(|g| g.ids.contains(&f.moment.id)) {
            // Counted, not named after a moment: nothing of a forgotten one may stay, not even its time.
            let last = fs::read_dir(&d).during("could not read the day's folder")?.flatten().filter_map(|f| f.path().file_stem()?.to_str()?.parse::<u32>().ok()).max();
            let at = d.join(format!("{:06}.{}", last.map_or(0, |n| n + 1), self.files.ending()));
            self.files.write(&at, &self.fresh, self.about.vector_model.as_deref().unwrap_or_default())?;
            self.groups.push(Group { at, ids: self.fresh.iter().map(|w| w.moment.id).collect() });
        }
        self.journal.rewrite(&[])?;
        self.fresh.clear();
        Ok(())
    }

    /// What was stored that is closest to `look`. Something is found whenever anything is stored: look at the
    /// picture before you say that it was there.
    pub fn recall(&self, look: &Look) -> Result<Vec<Hit>> {
        let n = self.about.vector_size.unwrap_or(0);
        let mut q = Vec::new();
        if let Some(v) = &look.vector {
            if v.is_empty() || !v.iter().all(|x| x.is_finite()) || !v.iter().map(|x| x * x).sum::<f32>().is_normal() {
                return err("the vector is empty, zero or has something in it that is not a number");
            }
            self.fits(None, v.len())?;
            unit(v, &mut q);
        }
        if look.near.is_some() != look.within.is_some() {
            return err("`near` and `within` belong together");
        }
        let asked = look.words.as_deref().map(words);
        let mut hits: Vec<(f32, usize)> = Vec::new();
        // How many moments have each word: a rare one says more than "the".
        let mut seen: Vec<(usize, HashSet<String>)> = Vec::new();
        for (i, m) in self.known.iter().enumerate() {
            let there = match (look.near, look.within, m.place) {
                (Some(a), Some(r), Some(p)) => m.map == look.map.as_deref().unwrap_or_default() && a.iter().zip(p).map(|(a, p)| (a - p) * (a - p)).sum::<f64>() <= r * r,
                (Some(_), ..) => false,
                _ => look.map.as_ref().is_none_or(|x| *x == m.map),
            };
            if !there || look.since.is_some_and(|t| m.time < t) || look.until.is_some_and(|t| m.time > t) || look.kind.as_ref().is_some_and(|k| *k != m.kind) {
                continue;
            }
            if let Some(a) = &asked {
                seen.push((i, words(&m.text).intersection(a).cloned().collect()));
            } else if !q.is_empty() {
                let v = &self.vectors[i * n..(i + 1) * n];
                if v.iter().any(|x| *x != 0.0) {
                    hits.push((dot(&q, v), i));
                }
            } else {
                hits.push((0.0, i));
            }
        }
        if let Some(a) = &asked {
            let all = seen.len() as f32;
            let worth: Vec<(&String, f32)> = a.iter().map(|w| (w, (1.0 + all / (1 + seen.iter().filter(|s| s.1.contains(w)).count()) as f32).ln())).collect();
            let most: f32 = worth.iter().map(|w| w.1).sum();
            for (i, s) in seen.iter().filter(|s| !s.1.is_empty()) {
                let w: f32 = worth.iter().filter(|w| s.contains(w.0)).map(|w| w.1).sum::<f32>() / most;
                let v = &self.vectors[i * n..(i + 1) * n];
                // Asked for both: the words choose, and both decide the order.
                hits.push((if q.is_empty() { w } else { (w + dot(&q, v)) / 2.0 }, *i));
            }
        }
        let timed = asked.is_none() && q.is_empty();
        hits.sort_by(|a, b| {
            let late = self.known[b.1].time.total_cmp(&self.known[a.1].time).then(b.1.cmp(&a.1));
            if timed {
                late
            } else {
                b.0.total_cmp(&a.0).then(late)
            }
        });
        hits.truncate(look.limit.unwrap_or(5));
        Ok(hits.into_iter().map(|(score, i)| Hit { score, note: self.notes.get(&self.known[i].id).cloned(), moment: self.known[i].clone() }).collect())
    }

    /// The picture of a moment, as it was stored. `None` if it has none.
    pub fn picture(&self, id: u64) -> Result<Option<Vec<u8>>> {
        if let Some(w) = self.fresh.iter().find(|w| w.moment.id == id) {
            return Ok(w.picture.clone());
        }
        match self.groups.iter().find_map(|g| Some((g, g.ids.iter().position(|i| *i == id)?))) {
            Some((g, row)) => self.files.picture(&g.at, row, id),
            None => err("there is no such moment"),
        }
    }

    /// Everything about a moment, with its picture and vector.
    pub fn whole(&self, id: u64) -> Result<Whole> {
        if let Some(w) = self.fresh.iter().find(|w| w.moment.id == id) {
            return Ok(w.clone());
        }
        let Some(g) = self.groups.iter().find(|g| g.ids.contains(&id)) else { return err("there is no such moment") };
        let mut w = self.files.index(&g.at)?.into_iter().find(|w| w.moment.id == id).ok_or(crate::Error("there is no such moment".into()))?;
        w.picture = self.picture(id)?;
        Ok(w)
    }

    /// Forgets these moments, and gives how many there were. When it returns, their pictures, words and vectors
    /// are in none of the memory's files. Copies made by others, such as a backup, are out of reach.
    pub fn forget(&mut self, ids: &[u64]) -> Result<usize> {
        let gone: HashSet<u64> = ids.iter().copied().collect();
        self.drop_notes(|id| gone.contains(&id))?;
        let before = self.known.len();
        let model = self.about.vector_model.clone().unwrap_or_default();
        // First the groups. If one fails, what was already forgotten stays forgotten.
        let mut i = 0;
        while i < self.groups.len() {
            let g = &self.groups[i];
            if !g.ids.iter().any(|x| gone.contains(x)) {
                i += 1;
                continue;
            }
            let mut keep = self.files.index(&g.at)?;
            for (row, w) in keep.iter_mut().enumerate().filter(|(_, w)| !gone.contains(&w.moment.id)) {
                w.picture = self.files.picture(&g.at, row, w.moment.id)?;
            }
            let lost: HashSet<u64> = g.ids.iter().filter(|x| gone.contains(x)).copied().collect();
            keep.retain(|w| !gone.contains(&w.moment.id));
            if keep.is_empty() {
                self.files.remove(&g.at)?;
                // Takes the day's folder away if this was the last of it.
                let _ = g.at.parent().map(fs::remove_dir);
                self.groups.remove(i);
            } else {
                self.files.replace(&g.at, &keep, &model)?;
                self.groups[i].ids.retain(|x| !gone.contains(x));
                i += 1;
            }
            self.unlearn(&lost);
        }
        if self.fresh.iter().any(|w| gone.contains(&w.moment.id)) {
            let keep: Vec<Whole> = self.fresh.iter().filter(|w| !gone.contains(&w.moment.id)).cloned().collect();
            self.journal.rewrite(&keep)?;
            self.fresh = keep;
            self.unlearn(&gone);
        }
        Ok(before - self.known.len())
    }

    fn unlearn(&mut self, gone: &HashSet<u64>) {
        let n = self.about.vector_size.unwrap_or(0);
        let mut to = 0;
        for i in 0..self.known.len() {
            if !gone.contains(&self.known[i].id) {
                self.known.swap(to, i);
                self.vectors.copy_within(i * n..(i + 1) * n, to * n);
                to += 1;
            }
        }
        self.known.truncate(to);
        self.vectors.truncate(to * n);
    }

    /// Forgets everything from before this time. Damaged files from earlier days go too.
    pub fn forget_before(&mut self, time: f64) -> Result<usize> {
        let (all, first, mut lost) = (self.top.join("moments"), day(time), false);
        for d in fs::read_dir(&all).during("could not read the memory")?.flatten().filter(|d| *d.file_name().to_string_lossy() < *first) {
            for f in fs::read_dir(d.path()).during("could not read the memory")?.flatten().map(|f| f.path()) {
                if !self.groups.iter().any(|g| g.at == f) {
                    if f.is_dir() { fs::remove_dir_all(&f) } else { fs::remove_file(&f) }.during("could not delete a damaged file")?;
                    lost = true;
                    let n = f.display().to_string();
                    self.damaged.retain(|d| !d.contains(&n));
                }
            }
            let _ = fs::remove_dir(d.path());
        }
        if lost {
            // Nobody can say which notes were about the moments in those files: all without a moment go.
            let known: HashSet<u64> = self.known.iter().map(|m| m.id).collect();
            self.drop_notes(|id| !known.contains(&id))?;
        }
        let ids: Vec<u64> = self.known.iter().filter(|m| m.time < time).map(|m| m.id).collect();
        self.forget(&ids)
    }

    /// Forgets everything, damaged files too.
    pub fn forget_everything(&mut self) -> Result<usize> {
        let n = self.known.len();
        self.drop_notes(|_| true)?;
        self.journal.rewrite(&[])?;
        self.fresh.clear();
        let all = self.top.join("moments");
        let h = half(&all);
        fs::rename(&all, &h).and_then(|_| fs::create_dir(&all)).and_then(|_| fs::remove_dir_all(&h)).during("could not delete the moments")?;
        settle(&self.top)?;
        (self.groups, self.known, self.vectors, self.damaged) = Default::default();
        // With nothing left to compare, the next vectors may come from another model.
        let a = About { vector_model: None, vector_size: None, ..self.about.clone() };
        put(&self.top.join("memory.json"), &serde_json::to_vec_pretty(&a).during("could not write memory.json")?)?;
        self.about = a;
        Ok(n)
    }

    pub fn stats(&self) -> Stats {
        Stats {
            moments: self.known.len(),
            in_journal: self.fresh.len(),
            groups: self.groups.len(),
            bytes: size(&self.top),
            files: self.about.files,
            vector_model: self.about.vector_model.clone(),
            vector_size: self.about.vector_size,
            damaged: self.damaged.clone(),
        }
    }
}
