// SPDX-License-Identifier: Apache-2.0
//! Run a trained actor in Rust: the observation normaliser and ELU network of a `model_N.npz` from
//! the MLX learner, mean action only. The same arithmetic as `Policy` in python/gpu_replay.py.

use std::collections::HashMap;
use std::path::Path;

/// Added to the normaliser's standard deviation, as the learner does.
const NORM_EPS: f32 = 1e-2;

struct Layer {
    /// rows x cols, row-major
    w: Vec<f32>,
    b: Vec<f32>,
    cols: usize,
}

pub struct Policy {
    mean: Vec<f32>,
    std: Vec<f32>,
    layers: Vec<Layer>,
}

impl Policy {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_npz(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_npz(bytes: &[u8]) -> Result<Self, String> {
        let mut a = read_npz(bytes)?;
        let mut take = |k: &str| a.remove(k).ok_or_else(|| format!("no array {k}: not a Geas walking or stand-up checkpoint"));
        let mean = take("actor_norm.mean")?.1;
        let mut std = take("actor_norm.std")?.1;
        std.iter_mut().for_each(|s| *s += NORM_EPS);
        let mut layers = Vec::new();
        while let Ok((shape, w)) = take(&format!("actor.mlp.layers.{}.weight", layers.len())) {
            let b = take(&format!("actor.mlp.layers.{}.bias", layers.len()))?.1;
            let &[rows, cols] = &shape[..] else { return Err("a layer's weight is not a matrix".into()) };
            layers.push(Layer { w, b, cols });
            let n = layers.len();
            let inputs = if n == 1 { mean.len() } else { layers[n - 2].b.len() };
            if cols != inputs || layers[n - 1].b.len() != rows {
                return Err(format!("layer {} does not fit the one before it", n - 1));
            }
        }
        if layers.is_empty() || std.len() != mean.len() {
            return Err("no actor network, or its normaliser does not match".into());
        }
        Ok(Self { mean, std, layers })
    }

    /// Answers `out` whatever it is given, for tests.
    #[cfg(test)]
    pub(crate) fn constant(inputs: usize, out: Vec<f32>) -> Self {
        let l = Layer { w: vec![0.0; inputs * out.len()], b: out, cols: inputs };
        Self { mean: vec![0.0; inputs], std: vec![1.0; inputs], layers: vec![l] }
    }

    pub fn inputs(&self) -> usize {
        self.mean.len()
    }

    pub fn outputs(&self) -> usize {
        self.layers.last().map_or(0, |l| l.b.len())
    }

    pub fn act(&self, obs: &[f32]) -> Vec<f32> {
        assert_eq!(obs.len(), self.inputs());
        let mut x: Vec<f32> = obs.iter().zip(&self.mean).zip(&self.std).map(|((o, m), s)| (o - m) / s).collect();
        for (k, l) in self.layers.iter().enumerate() {
            let last = k + 1 == self.layers.len();
            x = l
                .w
                .chunks_exact(l.cols)
                .zip(&l.b)
                .map(|(row, b)| {
                    let y = row.iter().zip(&x).map(|(w, x)| w * x).sum::<f32>() + b;
                    if last || y > 0.0 { y } else { y.exp_m1() }
                })
                .collect();
        }
        x
    }
}

type Array = (Vec<usize>, Vec<f32>);

/// The little-endian float32 arrays of an uncompressed .npz (what numpy and MLX write by default).
/// Arrays of other types are left out.
fn read_npz(z: &[u8]) -> Result<HashMap<String, Array>, String> {
    let short = || "the .npz file is cut short".to_string();
    let u16at = |i: usize| z.get(i..i + 2).map(|b| u16::from_le_bytes([b[0], b[1]]) as usize).ok_or_else(short);
    let u32at = |i: usize| z.get(i..i + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize).ok_or_else(short);
    // End of central directory: the last 22 bytes, or earlier if the file has a comment.
    let end = (0..=z.len().saturating_sub(22)).rev().find(|&i| z[i..].starts_with(b"PK\x05\x06")).ok_or("not an .npz file")?;
    let (count, mut at) = (u16at(end + 10)?, u32at(end + 16)?);
    let mut out = HashMap::new();
    for _ in 0..count {
        if !z.get(at..).is_some_and(|b| b.starts_with(b"PK\x01\x02")) {
            return Err("the .npz file's index is damaged".into());
        }
        let (method, size, local) = (u16at(at + 10)?, u32at(at + 24)?, u32at(at + 42)?);
        let (nn, nx, nc) = (u16at(at + 28)?, u16at(at + 30)?, u16at(at + 32)?);
        let name = String::from_utf8_lossy(z.get(at + 46..at + 46 + nn).ok_or_else(short)?).into_owned();
        at += 46 + nn + nx + nc;
        if method != 0 {
            return Err(format!("{name} is compressed: save the checkpoint with numpy.savez, not savez_compressed"));
        }
        let start = local + 30 + u16at(local + 26)? + u16at(local + 28)?;
        let data = z.get(start..start + size).ok_or_else(short)?;
        if let Some(a) = read_npy(data).map_err(|e| format!("{name}: {e}"))? {
            out.insert(name.trim_end_matches(".npy").to_string(), a);
        }
    }
    Ok(out)
}

fn read_npy(d: &[u8]) -> Result<Option<Array>, String> {
    if d.len() < 12 || !d.starts_with(b"\x93NUMPY") {
        return Err("not a .npy array".into());
    }
    let (len, start) = if d[6] == 1 {
        (u16::from_le_bytes([d[8], d[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes(d[8..12].try_into().unwrap()) as usize, 12)
    };
    let head = std::str::from_utf8(d.get(start..start + len).ok_or("cut short")?).map_err(|_| "bad header")?;
    if !head.contains("'<f4'") {
        return Ok(None);
    }
    let shape: Vec<usize> = head
        .split_once("'shape': (")
        .and_then(|(_, r)| r.split_once(')'))
        .ok_or("no shape in the header")?
        .0
        .split(',')
        .filter_map(|n| n.trim().parse().ok())
        .collect();
    if head.contains("'fortran_order': True") && shape.iter().filter(|&&n| n > 1).count() > 1 {
        return Err("column-major arrays are not supported".into());
    }
    let v: Vec<f32> = d[start + len..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    if v.len() != shape.iter().product::<usize>() {
        return Err("the data does not match the shape".into());
    }
    Ok(Some((shape, v)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// tests/data/tiny_actor.npz: 3 inputs, one hidden layer of 4, 2 outputs, written by numpy, with
    /// `obs` and the `act` that python/gpu_replay.py's Policy gives for it (tests/make_tiny_actor.py).
    const TINY: &[u8] = include_bytes!("../tests/data/tiny_actor.npz");

    #[test]
    fn matches_the_python_policy() {
        let p = Policy::from_npz(TINY).unwrap();
        assert_eq!((p.inputs(), p.outputs()), (3, 2));
        let a = read_npz(TINY).unwrap();
        for (o, want) in a["obs"].1.chunks(3).zip(a["act"].1.chunks(2)) {
            for (x, y) in p.act(o).iter().zip(want) {
                assert!((x - y).abs() < 1e-5, "{x} vs {y}");
            }
        }
    }

    #[test]
    fn damaged_files_are_errors_and_not_panics() {
        assert!(Policy::from_npz(b"").is_err());
        assert!(Policy::from_npz(b"PK\x05\x06 not really a zip file").is_err());
        for cut in (0..TINY.len()).step_by(7) {
            assert!(Policy::from_npz(&TINY[..cut]).is_err());
            assert!(Policy::from_npz(&TINY[cut + 1..]).is_err());
        }
    }
}
