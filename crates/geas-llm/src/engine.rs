// SPDX-License-Identifier: Apache-2.0
//! The next answer in a conversation. Text that has not changed since the last answer is not read again.

use std::path::Path;
use std::time::Instant;

use serde_json::{json, Value};

use crate::eyes::Eyes;
use crate::guide::{self, Fit, Skill};
use crate::model::Llm;
use crate::picture::Picture;
use crate::siglip::Siglip;
use crate::tokenizer::Tokenizer;
use crate::chat;
use geas_vla::gguf::{Gguf, LoadError};

/// Earlier points to go back to.
const POINTS: usize = 6;
/// The likeliest words a warmer answer picks from.
const PICK: usize = 40;
/// Most words that text and pictures together can have, when there is a picture.
const SEEING: usize = 4096;
/// Most points of a picture: 1024 make one word.
const SHARP: usize = 786_432;
/// For a yes or no about it, less is enough, and quicker.
const GLANCE: usize = 230_400;

pub struct Engine {
    /// Before the models' own weights, which hold on to the device.
    eyes: Option<Eyes>,
    finder: Option<Siglip>,
    /// Reads what has pictures in it, so that the conversation in `llm` is still there afterwards.
    aside: Option<Llm>,
    llm: Llm,
    t: Tokenizer,
    /// What the model holds now.
    held: Vec<u32>,
    /// Kept points: how many words were held, and when it was last of use.
    points: Vec<Option<(usize, u64)>>,
    clock: u64,
    marks: Marks,
    random: u64,
}

struct Marks {
    start: u32,
    end: u32,
    stop: u32,
    call: u32,
    think: u32,
    picture: Option<u32>,
}

#[derive(Debug, Default)]
pub struct Answer {
    pub text: String,
    /// Skill and settings.
    pub calls: Vec<(String, Value)>,
    pub words_in: usize,
    /// Of those, how many it still held.
    pub held: usize,
    pub words_out: usize,
    pub read_ms: f64,
    pub write_ms: f64,
    /// "stop", "tool_calls" or "length".
    pub end: &'static str,
}

#[derive(Debug, PartialEq)]
pub enum Fail {
    Stopped,
    Refused(String),
}

pub struct Ask<'a> {
    pub messages: &'a [Value],
    pub tools: &'a [Value],
    /// 0 always takes the likeliest word.
    pub warmth: f32,
    pub most: usize,
}

impl Engine {
    pub fn load(path: &Path, room: usize, cpu: bool) -> Result<Self, LoadError> {
        let t = Tokenizer::load(&Gguf::head(path)?)?;
        let m = |s: &str| t.special(s).ok_or_else(|| LoadError(format!("the tokenizer has no {s}")));
        let marks = Marks { start: m("<|im_start|>")?, end: m("<|im_end|>")?, stop: m("<|endoftext|>")?, call: m("<tool_call>")?, think: m("<think>")?, picture: t.special("<|image_pad|>") };
        Ok(Self { eyes: None, finder: None, aside: None, llm: Llm::load(path, room, POINTS, cpu)?, t, held: Vec::new(), points: vec![None; POINTS], clock: 0, marks, random: 0x9e3779b97f4a7c15 })
    }

    /// Lets it see: the `mmproj` file of this model, or its original file.
    pub fn open_eyes(&mut self, path: &Path) -> Result<(), LoadError> {
        let e = Eyes::load(path, self.llm.be.clone())?;
        if e.width() != self.llm.width() || self.marks.picture.is_none() {
            return Err(LoadError(format!("{} belongs to another model: this one is {} wide, and it gives {}", path.display(), self.llm.width(), e.width())));
        }
        self.eyes = Some(e);
        Ok(())
    }
    /// Lets it find pictures by words: the folder of a SigLIP2 model.
    pub fn open_finder(&mut self, folder: &Path) -> Result<(), LoadError> {
        self.finder = Some(Siglip::load(folder, self.llm.be.clone())?);
        Ok(())
    }
    pub fn finder(&self) -> Option<&Siglip> {
        self.finder.as_ref()
    }
    pub fn can_see(&self) -> bool {
        self.eyes.is_some()
    }

    /// How sure it is, from 0 to 1, that `what` ("a teddy bear") is in the picture.
    pub fn look(&mut self, picture: &[u8], what: &str) -> Result<f32, Fail> {
        let what: String = what.chars().take(300).collect();
        let parts = json!([{ "type": "image_url", "image_url": { "url": "data:image/x;base64," } },
            { "type": "text", "text": format!("Is there {} in this picture? Answer yes only if you can clearly see it. Answer with one word, yes or no.", what.trim()) }]);
        let (tokens, _) = chat::read(&self.t, &[json!({ "role": "user", "content": parts })], &[]).map_err(Fail::Refused)?;
        let p = Picture::open(picture).map_err(Fail::Refused)?;
        let next = self.beside(|me| me.read_seeing(&tokens, &[p], GLANCE, &mut || true))??;
        let share = |words: [&str; 3]| {
            let id = |w: &str| {
                let mut v = Vec::new();
                self.t.encode(w, &mut v);
                v[0] as usize
            };
            words.map(|w| next[id(w)])
        };
        let (yes, no) = (share(["Yes", "yes", "YES"]), share(["No", "no", "NO"]));
        let most = yes.iter().chain(&no).copied().fold(f32::MIN, f32::max);
        let sum = |x: [f32; 3]| x.iter().map(|x| (x - most).exp()).sum::<f32>();
        Ok(sum(yes) / (sum(yes) + sum(no)))
    }

    /// Does something with an empty model and comes back to the conversation.
    fn beside<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> Result<R, Fail> {
        let mut other = match self.aside.take() {
            Some(l) => l,
            None => self.llm.beside(SEEING, 0).map_err(|e| Fail::Refused(e.0))?,
        };
        other.clear();
        let (mut held, mut points) = (Vec::new(), Vec::new());
        let mut swap = |me: &mut Self| {
            std::mem::swap(&mut me.llm, &mut other);
            std::mem::swap(&mut me.held, &mut held);
            std::mem::swap(&mut me.points, &mut points);
        };
        swap(self);
        let r = f(self);
        swap(self);
        self.aside = Some(other);
        Ok(r)
    }

    /// Reads a prompt with pictures in it, from the start.
    fn read_seeing(&mut self, prompt: &[u32], pictures: &[Picture], most: usize, go: &mut impl FnMut() -> bool) -> Result<Vec<f32>, Fail> {
        let mut pictures = pictures.iter();
        let mut next = Vec::new();
        let mark = self.marks.picture;
        for part in prompt.split_inclusive(|t| Some(*t) == mark) {
            let (words, seeing) = match part.split_last() {
                Some((l, before)) if Some(*l) == mark => (before, pictures.next()),
                _ => (part, None),
            };
            if !words.is_empty() {
                next = self.read_on(words, go)?;
            }
            if let Some(p) = seeing {
                if !go() {
                    return Err(Fail::Stopped);
                }
                let e = self.eyes.as_ref().ok_or_else(|| Fail::Refused("this model was started without its picture part".into()))?;
                let s = e.see(p, most).map_err(Fail::Refused)?;
                if self.llm.at + s.wide * s.high + 64 > self.llm.room {
                    return Err(Fail::Refused("there is too much in this message: send fewer pictures".into()));
                }
                self.llm.read_picture(&s.rows, s.wide, s.high);
            }
        }
        Ok(next)
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.t
    }
    pub fn llm(&mut self) -> &mut Llm {
        &mut self.llm
    }
    pub fn device(&self) -> &str {
        &self.llm.be.name
    }

    /// `go` is asked before every word; false stops at once.
    pub fn answer(&mut self, a: &Ask, mut go: impl FnMut() -> bool) -> Result<Answer, Fail> {
        let (prompt, pictures) = chat::read(&self.t, a.messages, a.tools).map_err(Fail::Refused)?;
        if pictures.is_empty() {
            return self.say(a, &prompt, &[], &mut go);
        }
        let pictures = pictures.iter().map(|p| Picture::open(p)).collect::<Result<Vec<_>, _>>().map_err(Fail::Refused)?;
        self.beside(|me| me.say(a, &prompt, &pictures, &mut go))?
    }

    fn say(&mut self, a: &Ask, prompt: &[u32], pictures: &[Picture], mut go: &mut impl FnMut() -> bool) -> Result<Answer, Fail> {
        if prompt.len() + 64 > self.llm.room {
            return Err(Fail::Refused(format!("this conversation is {} words long and the model holds {}. Start a new one", prompt.len(), self.llm.room)));
        }
        let skills: Vec<Skill> = a.tools.iter().filter_map(Skill::read).collect();
        let mut out = Answer { words_in: prompt.len(), ..Answer::default() };
        let t = Instant::now();
        let mut next = if pictures.is_empty() {
            out.held = self.go_back(prompt);
            self.read_prompt(prompt, &mut go)?
        } else {
            let next = self.read_seeing(prompt, pictures, SHARP, &mut go)?;
            out.words_in = self.llm.at;
            next
        };
        out.read_ms = ms(t);
        let t = Instant::now();
        let most = a.most.min(self.llm.room - out.words_in);
        let mut said = Vec::new();
        // The call being written: its text so far.
        let mut call: Option<Vec<u8>> = None;
        out.end = "length";
        while out.words_out < most {
            let id = match &call {
                Some(text) => self.guided(&skills, text, &mut next).ok_or_else(|| Fail::Refused("the model could not finish a skill call".into()))?,
                None => {
                    // It was asked not to think aloud, and may not call what it has not got.
                    next[self.marks.think as usize] = f32::NEG_INFINITY;
                    if skills.is_empty() {
                        next[self.marks.call as usize] = f32::NEG_INFINITY;
                    }
                    self.pick(&next, a.warmth)
                }
            };
            out.words_out += 1;
            if id == self.marks.end || id == self.marks.stop {
                out.end = "stop";
                break;
            }
            match &mut call {
                Some(text) => {
                    text.extend_from_slice(self.t.bytes_of(id));
                    if let Some(c) = std::str::from_utf8(text).ok().and_then(|s| guide::call(&skills, s)) {
                        out.calls.push(c);
                        call = None;
                    }
                }
                None if id == self.marks.call => call = Some(Vec::new()),
                // After a call only more calls count.
                None if out.calls.is_empty() => said.push(id),
                None => {}
            }
            next = self.read_on(&[id], &mut go)?;
        }
        if !out.calls.is_empty() {
            out.end = "tool_calls";
        }
        out.write_ms = ms(t);
        out.text = self.t.decode(&said).trim().to_string();
        Ok(out)
    }

    /// Go back to the furthest kept point that the new text shares, and say how many words that saves.
    fn go_back(&mut self, prompt: &[u32]) -> usize {
        // At least one word is always read: the answer starts from it.
        let same = self.held.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len() - 1);
        self.clock += 1;
        if same == self.held.len() && same > 0 {
            return same;
        }
        match (0..self.points.len()).filter(|n| self.points[*n].is_some_and(|p| p.0 <= same)).max_by_key(|n| self.points[*n].unwrap().0) {
            Some(n) => {
                let at = self.points[n].unwrap().0;
                self.points[n] = Some((at, self.clock));
                self.llm.back(n, at);
                self.held.truncate(at);
            }
            None => {
                self.llm.clear();
                self.held.clear();
            }
        }
        // Points in text that is gone are gone too.
        self.points.iter_mut().for_each(|p| *p = p.filter(|p| p.0 <= same));
        self.held.len()
    }

    /// Read the rest of the prompt and keep the points the next one is likely to come back to: the end of the
    /// instructions, where a person spoke last, and the last place two prompts parted.
    fn read_prompt(&mut self, prompt: &[u32], go: &mut impl FnMut() -> bool) -> Result<Vec<f32>, Fail> {
        let starts: Vec<usize> = prompt.iter().enumerate().filter(|(_, t)| **t == self.marks.start).map(|(n, _)| n).collect();
        let mut stops: Vec<usize> = starts.get(1).into_iter().chain(starts.iter().rev().take(2)).copied().filter(|s| *s > self.held.len()).collect();
        stops.sort_unstable();
        stops.dedup();
        for s in stops {
            self.read_on(&prompt[self.held.len()..s], go)?;
            self.keep();
        }
        self.read_on(&prompt[self.held.len()..], go)
    }

    fn keep(&mut self) {
        let at = self.held.len();
        if self.points.iter().flatten().any(|p| p.0 == at) {
            return;
        }
        // A free place, or the one that has been of no use the longest; never the end of the instructions.
        let first = self.points.iter().flatten().map(|p| p.0).min();
        let n = (0..self.points.len()).min_by_key(|n| match self.points[*n] {
            None => 0,
            Some(p) if Some(p.0) == first => u64::MAX,
            Some(p) => p.1 + 1,
        });
        if let Some(n) = n {
            self.llm.keep(n);
            self.points[n] = Some((at, self.clock));
        }
    }

    fn read_on(&mut self, tokens: &[u32], go: &mut impl FnMut() -> bool) -> Result<Vec<f32>, Fail> {
        let before = self.llm.at;
        match self.llm.read(tokens, go) {
            Some(l) => {
                let l = std::mem::take(l);
                self.held.extend_from_slice(tokens);
                Ok(l)
            }
            None => {
                self.held.extend_from_slice(&tokens[..self.llm.at - before]);
                Err(Fail::Stopped)
            }
        }
    }

    /// The likeliest word that leaves the call possible.
    fn guided(&self, skills: &[Skill], text: &[u8], next: &mut [f32]) -> Option<u32> {
        for _ in 0..2000 {
            let id = best(next);
            if next[id] == f32::NEG_INFINITY {
                return None;
            }
            let all = [text, self.t.bytes_of(id as u32)].concat();
            let fits = match std::str::from_utf8(&all) {
                Ok(s) => guide::fit(skills, s) != Fit::No,
                // A letter may be split over two words: judge what is whole.
                Err(e) => e.error_len().is_none() && guide::fit(skills, std::str::from_utf8(&all[..e.valid_up_to()]).unwrap()) == Fit::Partly,
            };
            if fits && !self.t.bytes_of(id as u32).is_empty() && id as u32 != self.marks.end {
                return Some(id as u32);
            }
            next[id] = f32::NEG_INFINITY;
        }
        None
    }

    fn pick(&mut self, next: &[f32], warmth: f32) -> u32 {
        if warmth <= 0.0 {
            return best(next) as u32;
        }
        let mut top: Vec<(f32, u32)> = next.iter().enumerate().map(|(n, p)| (*p, n as u32)).collect();
        top.select_nth_unstable_by(PICK, |a, b| b.0.total_cmp(&a.0));
        top.truncate(PICK);
        let most = top.iter().map(|x| x.0).fold(f32::MIN, f32::max);
        let share: Vec<f32> = top.iter().map(|x| ((x.0 - most) / warmth).exp()).collect();
        // xorshift
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        let mut r = (self.random >> 40) as f32 / (1u64 << 24) as f32 * share.iter().sum::<f32>();
        for (s, x) in share.iter().zip(&top) {
            r -= s;
            if r <= 0.0 {
                return x.1;
            }
        }
        top[0].1
    }
}

fn best(p: &[f32]) -> usize {
    let mut b = 0;
    for (n, x) in p.iter().enumerate() {
        if *x > p[b] {
            b = n;
        }
    }
    b
}

fn ms(t: Instant) -> f64 {
    (t.elapsed().as_secs_f64() * 1e4).round() / 10.0
}

impl Answer {
    /// As OpenAI's chat format has it, with our own times beside.
    pub fn to_value(&self, model: &str, id: u64) -> Value {
        let calls: Vec<Value> = self.calls.iter().enumerate().map(|(n, (name, args))| json!({ "id": format!("call_{id}_{n}"), "type": "function", "function": { "name": name, "arguments": args.to_string() } })).collect();
        let mut m = json!({ "role": "assistant", "content": self.text });
        if !calls.is_empty() {
            m["tool_calls"] = json!(calls);
        }
        json!({
            "id": format!("geas-{id}"), "object": "chat.completion", "model": model,
            "choices": [{ "index": 0, "message": m, "finish_reason": self.end }],
            "usage": { "prompt_tokens": self.words_in, "completion_tokens": self.words_out, "total_tokens": self.words_in + self.words_out, "prompt_tokens_details": { "cached_tokens": self.held } },
            "timings": { "read_ms": self.read_ms, "write_ms": self.write_ms },
        })
    }
}
