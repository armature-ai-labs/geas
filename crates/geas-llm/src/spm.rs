// SPDX-License-Identifier: Apache-2.0
//! Gemma's tokenizer, which SigLIP2 uses: letters are joined two by two, the pair with the best score first. From
//! Google's own `tokenizer.model`.

use std::collections::HashMap;
use std::path::Path;

pub struct Pieces {
    /// What a piece is called, and its number and score.
    ids: HashMap<Vec<u8>, (u32, f32)>,
    bytes: [u32; 256],
    unknown: u32,
    pub end: u32,
    pub pad: u32,
}

/// One number of a protocol buffer.
fn number(b: &mut &[u8]) -> Option<u64> {
    let mut n = 0;
    for k in 0..10 {
        let (x, rest) = b.split_first()?;
        *b = rest;
        n |= ((x & 127) as u64) << (7 * k);
        if x & 128 == 0 {
            return Some(n);
        }
    }
    None
}
/// Its fields: the number of each, and what is in it. Numbers come out as their bytes.
fn fields(mut b: &[u8]) -> Option<Vec<(u64, &[u8], u64)>> {
    let mut out = Vec::new();
    while !b.is_empty() {
        let key = number(&mut b)?;
        let size = match key & 7 {
            0 => {
                out.push((key >> 3, &[][..], number(&mut b)?));
                continue;
            }
            1 => 8,
            2 => number(&mut b)? as usize,
            5 => 4,
            _ => return None,
        };
        let (x, rest) = b.split_at_checked(size)?;
        out.push((key >> 3, x, 0));
        b = rest;
    }
    Some(out)
}

impl Pieces {
    pub fn load(path: &Path) -> Result<Pieces, String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::new(&b).ok_or_else(|| format!("{} is not a tokenizer that this can read", path.display()))
    }

    fn new(b: &[u8]) -> Option<Pieces> {
        let (mut ids, mut bytes) = (HashMap::new(), [u32::MAX; 256]);
        let (mut unknown, mut end, mut pad) = (None, None, None);
        for (n, (_, piece, _)) in fields(b)?.into_iter().filter(|f| f.0 == 1).enumerate() {
            let (mut text, mut score, mut kind) = (&[][..], 0.0, 1);
            for (k, x, v) in fields(piece)? {
                match k {
                    1 => text = x,
                    2 => score = f32::from_le_bytes(x.try_into().ok()?),
                    3 => kind = v,
                    _ => {}
                }
            }
            let n = n as u32;
            match kind {
                2 => unknown = Some(n),
                3 if text == b"<eos>" => end = Some(n),
                3 if text == b"<pad>" => pad = Some(n),
                // <0x0A> and so on, for letters it does not know.
                6 => bytes[u8::from_str_radix(std::str::from_utf8(text).ok()?.get(3..5)?, 16).ok()? as usize] = n,
                1 => _ = ids.insert(text.to_vec(), (n, score)),
                // Runs of spaces or line ends come before everything else, the longest first. Markers such as
                // <start_of_turn> are left out: nobody can type one.
                4 if std::str::from_utf8(text).is_ok_and(|t| t.chars().all(|c| matches!(c, '\u{2581}' | '\n' | '\t'))) => _ = ids.insert(text.to_vec(), (n, text.len() as f32)),
                _ => {}
            }
        }
        (!ids.is_empty() && bytes.iter().all(|b| *b != u32::MAX)).then_some(Pieces { ids, bytes, unknown: unknown?, end: end?, pad: pad? })
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let text = text.replace(' ', "\u{2581}");
        let mut at: Vec<(usize, usize)> = text.char_indices().map(|(n, c)| (n, n + c.len_utf8())).collect();
        let b = text.as_bytes();
        let best = |at: &[(usize, usize)]| {
            at.windows(2).enumerate().filter_map(|(k, w)| self.ids.get(&b[w[0].0..w[1].1]).map(|p| (p.1, k))).max_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)))
        };
        while let Some((_, k)) = best(&at) {
            at[k].1 = at[k + 1].1;
            at.remove(k + 1);
        }
        let mut out = Vec::new();
        for (from, to) in at {
            match self.ids.get(&b[from..to]) {
                Some(p) => out.push(p.0),
                None => out.extend(b[from..to].iter().map(|x| self.bytes[*x as usize])),
            }
        }
        debug_assert!(!out.contains(&self.unknown));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(text: &[u8], score: f32, kind: u8) -> Vec<u8> {
        let mut p = vec![10, text.len() as u8];
        p.extend(text);
        p.push(21);
        p.extend(score.to_le_bytes());
        p.extend([24, kind]);
        [vec![10, p.len() as u8], p].concat()
    }

    #[test]
    fn best_pair_first_and_bytes_for_the_rest() {
        let mut m = [piece(b"<pad>", 0.0, 3), piece(b"<eos>", 0.0, 3), piece(b"<unk>", 0.0, 2)].concat();
        (0..=255).for_each(|b| m.extend(piece(format!("<0x{b:02X}>").as_bytes(), 0.0, 6)));
        for (t, s) in [("a", -9.0), ("b", -9.0), ("c", -9.0), ("ab", -2.0), ("bc", -1.0), ("abc", -3.0), ("\u{2581}", -9.0)] {
            m.extend(piece(t.as_bytes(), s, 1));
        }
        let p = Pieces::new(&m).unwrap();
        let first = 259;
        assert_eq!(p.encode("abc"), [first + 5]);
        assert_eq!(p.encode("ab bcé"), [first + 3, first + 6, first + 4, 3 + 0xc3, 3 + 0xa9]);
        m.extend(piece("\u{2581}\u{2581}".as_bytes(), 0.0, 4));
        m.extend(piece(b"<start>", 0.0, 4));
        let p = Pieces::new(&m).unwrap();
        assert_eq!(p.encode("ab  c"), [first + 3, first + 7, first + 2]);
        assert!(p.encode("<start>").len() > 1);
        assert_eq!((p.pad, p.end, p.encode("")), (0, 1, vec![]));
        assert!(Pieces::new(b"\x0a\xff").is_none());
    }
}
