// SPDX-License-Identifier: Apache-2.0
//! The newest moments, in one file that only grows, until there are enough for a group.
//!
//! `GEASMEM1`, then for each moment: length (4 bytes), check number (4 bytes), and that many bytes holding the
//! length of the text part, the text part (JSON), the vector and the picture. All numbers little-endian.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::files::put;
use crate::{err, During, Moment, Result, Whole};

const HEAD: &[u8; 8] = b"GEASMEM1";

#[derive(Serialize, Deserialize)]
struct Text {
    #[serde(flatten)]
    moment: Moment,
    /// How many numbers the vector has.
    vector: Option<usize>,
    picture: Option<usize>,
}

pub(crate) struct Journal {
    at: PathBuf,
    file: File,
    end: u64,
    /// Whether every moment must have reached the disk before the next one. Without it a power cut can take the
    /// last few; a crash of the program cannot.
    sure: bool,
    /// Set when a write failed halfway and could not be undone. Nothing more is added then.
    broken: bool,
}

fn pack(w: &Whole) -> Result<Vec<u8>> {
    let t = serde_json::to_vec(&Text { moment: w.moment.clone(), vector: w.vector.as_ref().map(Vec::len), picture: w.picture.as_ref().map(Vec::len) }).during("could not write the moment")?;
    let (v, p) = (w.vector.as_deref().unwrap_or(&[]), w.picture.as_deref().unwrap_or(&[]));
    let n = 4 + t.len() + v.len() * 4 + p.len();
    let mut b = Vec::with_capacity(8 + n);
    b.extend((n as u32).to_le_bytes());
    b.extend([0; 4]);
    b.extend((t.len() as u32).to_le_bytes());
    b.extend(t);
    v.iter().for_each(|x| b.extend(x.to_le_bytes()));
    b.extend(p);
    let c = crc32fast::hash(&b[8..]);
    b[4..8].copy_from_slice(&c.to_le_bytes());
    Ok(b)
}
fn unpack(b: &[u8]) -> Option<Whole> {
    let n = u32::from_le_bytes(b.get(..4)?.try_into().ok()?) as usize;
    let t: Text = serde_json::from_slice(b.get(4..4 + n)?).ok()?;
    let rest = &b[4 + n..];
    let v = t.vector.unwrap_or(0).checked_mul(4)?;
    if v.checked_add(t.picture.unwrap_or(0))? != rest.len() {
        return None;
    }
    let vector = t.vector.map(|_| rest[..v].as_chunks().0.iter().map(|c| f32::from_le_bytes(*c)).collect());
    Some(Whole { moment: t.moment, vector, picture: t.picture.map(|_| rest[v..].to_vec()) })
}

impl Journal {
    /// Opens it, or makes it. Also gives what is in it, and how many moments could not be read.
    pub(crate) fn open(at: &Path, sure: bool) -> Result<(Journal, Vec<Whole>, usize)> {
        let what = "could not open the newest moments";
        if !at.exists() {
            put(at, HEAD)?;
        }
        let mut file = OpenOptions::new().read(true).write(true).open(at).during(what)?;
        let mut all = Vec::new();
        file.read_to_end(&mut all).during(what)?;
        if all.get(..8) != Some(HEAD) {
            return err(format!("{} is not a file of this memory, or it is damaged", at.display()));
        }
        let (mut found, mut bad, mut i) = (Vec::new(), 0, 8);
        while let Some(h) = all.get(i..i + 8) {
            let n = u32::from_le_bytes([h[0], h[1], h[2], h[3]]) as usize;
            let Some(b) = all.get(i + 8..i + 8 + n) else { break };
            let good = crc32fast::hash(b).to_le_bytes() == h[4..8];
            match unpack(b).filter(|_| good) {
                Some(w) => found.push(w),
                // The last one may be half written. One in the middle is damage.
                None if i + 8 + n == all.len() => break,
                None => bad += 1,
            }
            i += 8 + n;
        }
        // What follows was being written when it stopped; nobody was told that it was stored.
        if i < all.len() {
            file.set_len(i as u64).and_then(|_| file.sync_all()).during(what)?;
        }
        Ok((Journal { at: at.to_path_buf(), file, end: i as u64, sure, broken: false }, found, bad))
    }
    pub(crate) fn add(&mut self, w: &Whole) -> Result<()> {
        if self.broken {
            return err("an earlier moment could not be written. Open the memory again");
        }
        let b = pack(w)?;
        let r = self.file.seek(SeekFrom::Start(self.end)).and_then(|_| self.file.write_all(&b)).and_then(|_| if self.sure { self.file.sync_data() } else { Ok(()) });
        if r.is_err() {
            self.broken = self.file.set_len(self.end).is_err();
            return r.during("could not store the moment");
        }
        self.end += b.len() as u64;
        Ok(())
    }
    /// Starts again with only these.
    pub(crate) fn rewrite(&mut self, keep: &[Whole]) -> Result<()> {
        let mut b = HEAD.to_vec();
        for w in keep {
            b.extend(pack(w)?);
        }
        put(&self.at, &b)?;
        // The old file, still open here, has no name any more.
        self.file = OpenOptions::new().read(true).write(true).open(&self.at).during("could not open the newest moments")?;
        self.end = b.len() as u64;
        self.broken = false;
        Ok(())
    }
}
