// SPDX-License-Identifier: Apache-2.0
//! Qwen's tokenizer: text is cut into words, numbers and punctuation, and each piece is built up from bytes by the
//! merges in the model file.
//!
//! Text is not brought into Unicode's NFC form first, as the reference does; keyboards already send that.

use std::collections::HashMap;

use geas_vla::gguf::{Gguf, LoadError};

use crate::unicode::{is_letter, is_mark};

pub struct Tokenizer {
    /// What each token stands for, in bytes.
    tokens: Vec<Vec<u8>>,
    bytes: [u32; 256],
    /// Two neighbours: how early they join, and what they become.
    merges: HashMap<(u32, u32), (u32, u32)>,
    special: HashMap<String, u32>,
}

impl Tokenizer {
    pub fn load(g: &Gguf) -> Result<Self, LoadError> {
        let pre = g.str_or("tokenizer.ggml.pre", "");
        if g.str_or("tokenizer.ggml.model", "") != "gpt2" || pre != "qwen35" {
            return Err(LoadError(format!("this tokenizer ({pre}) is not Qwen3.5's")));
        }
        Self::new(&g.strings("tokenizer.ggml.tokens"), &g.i32s("tokenizer.ggml.token_type"), &g.strings("tokenizer.ggml.merges"))
    }

    /// `kinds`: 1 for ordinary tokens. All others stand for their own text and never come out of ordinary text.
    pub fn new(tokens: &[String], kinds: &[i32], merges: &[String]) -> Result<Self, LoadError> {
        // The file writes each byte as a printable character.
        let plain = |b: u32| matches!(b, 33..=126 | 161..=172 | 174..=255);
        let mut shown = HashMap::new();
        let mut extra = 256;
        for b in 0..256u32 {
            let c = if plain(b) { b } else { extra += 1; extra - 1 };
            shown.insert(char::from_u32(c).unwrap(), b as u8);
        }
        let (mut out, mut special, mut ids) = (Vec::with_capacity(tokens.len()), HashMap::new(), HashMap::with_capacity(tokens.len()));
        for (n, t) in tokens.iter().enumerate() {
            if kinds.get(n).is_some_and(|k| *k != 1) {
                special.insert(t.clone(), n as u32);
                out.push(t.as_bytes().to_vec());
                continue;
            }
            out.push(t.chars().map(|c| shown.get(&c).copied().unwrap_or(b'?')).collect());
            ids.insert(t.as_str(), n as u32);
        }
        let missing = |what: &str| LoadError(format!("the tokenizer has no token for {what}"));
        let mut bytes = [0; 256];
        for (c, b) in &shown {
            bytes[*b as usize] = *ids.get(c.to_string().as_str()).ok_or_else(|| missing("every byte"))?;
        }
        let mut joined = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            let (a, b) = m.split_once(' ').ok_or_else(|| missing("a merge"))?;
            let id = |t: &str| ids.get(t).copied().ok_or_else(|| missing(t));
            joined.insert((id(a)?, id(b)?), (rank as u32, id(&format!("{a}{b}"))?));
        }
        Ok(Self { tokens: out, bytes, merges: joined, special })
    }

    /// A marker such as `<|im_end|>`.
    pub fn special(&self, name: &str) -> Option<u32> {
        self.special.get(name).copied()
    }

    /// Ordinary text. A marker written in it stays text, so nobody can type one.
    pub fn encode(&self, text: &str, out: &mut Vec<u32>) {
        let c: Vec<(usize, char)> = text.char_indices().collect();
        let mut i = 0;
        while i < c.len() {
            let end = piece(&c, i);
            let to = c.get(end).map_or(text.len(), |x| x.0);
            self.join(&text.as_bytes()[c[i].0..to], out);
            i = end;
        }
    }

    fn join(&self, piece: &[u8], out: &mut Vec<u32>) {
        let mut t: Vec<u32> = piece.iter().map(|b| self.bytes[*b as usize]).collect();
        while let Some((_, id, at)) = t.windows(2).enumerate().filter_map(|(n, w)| self.merges.get(&(w[0], w[1])).map(|(rank, id)| (*rank, *id, n))).min() {
            t[at] = id;
            t.remove(at + 1);
        }
        out.extend(t);
    }

    pub fn bytes_of(&self, id: u32) -> &[u8] {
        self.tokens.get(id as usize).map_or(&[], |t| t)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&ids.iter().flat_map(|i| self.bytes_of(*i)).copied().collect::<Vec<u8>>()).into_owned()
    }
}

/// Where the piece that starts at `i` ends. Qwen's rule, in order:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+`
fn piece(c: &[(usize, char)], i: usize) -> usize {
    let at = |n: usize| c.get(n).map(|x| x.1);
    let word = |n: usize| at(n).is_some_and(|c| is_letter(c) || is_mark(c));
    let run = |mut n: usize, f: &dyn Fn(char) -> bool| {
        while at(n).is_some_and(f) {
            n += 1;
        }
        n
    };
    let first = c[i].1;
    if first == '\'' {
        let low = |n: usize| at(n).map(|c| c.to_ascii_lowercase());
        match (low(i + 1), low(i + 2)) {
            (Some('s' | 't' | 'm' | 'd'), _) => return i + 2,
            (Some('r' | 'v'), Some('e')) | (Some('l'), Some('l')) => return i + 3,
            _ => {}
        }
    }
    let letters = |n: usize| run(n, &|c| is_letter(c) || is_mark(c));
    if !matches!(first, '\r' | '\n') && !is_letter(first) && !first.is_numeric() && word(i + 1) {
        return letters(i + 1);
    }
    if word(i) {
        return letters(i);
    }
    if first.is_numeric() {
        return i + 1;
    }
    let sign = |c: char| !c.is_whitespace() && !is_letter(c) && !is_mark(c) && !c.is_numeric();
    let from = if first == ' ' { i + 1 } else { i };
    let end = run(from, &sign);
    if end > from {
        return run(end, &|c| matches!(c, '\r' | '\n'));
    }
    let end = run(i, &char::is_whitespace);
    if let Some(n) = (i..end).rev().find(|n| matches!(c[*n].1, '\r' | '\n')) {
        return n + 1;
    }
    if end < c.len() && end - i > 1 {
        end - 1
    } else {
        end
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut(t: &str) -> Vec<&str> {
        let c: Vec<(usize, char)> = t.char_indices().collect();
        let (mut i, mut out) = (0, Vec::new());
        while i < c.len() {
            let e = piece(&c, i);
            out.push(&t[c[i].0..c.get(e).map_or(t.len(), |x| x.0)]);
            i = e;
        }
        out
    }

    #[test]
    fn text_is_cut_as_qwen_cuts_it() {
        assert_eq!(cut("I'll walk 12 cm, OK?\n\nYes"), ["I", "'ll", " walk", " ", "1", "2", " cm", ",", " OK", "?\n\n", "Yes"]);
        assert_eq!(cut("a   b  "), ["a", "  ", " b", "  "]);
        assert_eq!(cut(" \n  x"), [" \n", " ", " x"]);
        // Vowel signs and the joining mark stay in the word.
        assert_eq!(cut("बच्चा चलो।"), ["बच्चा", " चलो", "।"]);
    }

    #[test]
    fn merges_join_the_earliest_pair_first() {
        let shown: Vec<String> = { let mut e = 255; (0..256u32).map(|b| if matches!(b, 33..=126 | 161..=172 | 174..=255) { b } else { e += 1; e }).map(|c| char::from_u32(c).unwrap().to_string()).collect() };
        let mut tokens = shown;
        tokens.extend(["ab", "bc", "abc", "<|end|>"].map(String::from));
        let mut kinds = vec![1; 259];
        kinds.push(3);
        let t = Tokenizer::new(&tokens, &kinds, &["b c".into(), "a b".into(), "ab c".into()]).unwrap();
        let mut out = Vec::new();
        t.encode("abc<|end|>", &mut out);
        assert_eq!(out[..2], [97, 257]);
        assert!(!out.contains(&t.special("<|end|>").unwrap()));
        assert_eq!(t.decode(&out), "abc<|end|>");
    }
}
