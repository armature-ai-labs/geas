// SPDX-License-Identifier: Apache-2.0
//! The part of Qwen3.5 that turns a picture into something the language model reads like words. From the separate
//! `mmproj` file that comes with a GGUF model, or from the original model file.

use std::path::Path;
use std::sync::Arc;

use geas_ggml_sys as sys;
use geas_vla::ggml::{download, set_input, set_output, upload, Backends, Ctx, Staged, T};
use geas_vla::gguf::{Gguf, LoadError};
use geas_vla::safetensors::Safetensors;

use crate::picture::{Picture, Smooth};
use crate::tower::{line, norm, ready, run, Block, W};

/// Points on a side that become one; then squares of this many, each way, become one word.
const SIDE: usize = 16;
const JOIN: usize = 2;
/// A picture is brought to a size between these.
const SMALLEST: usize = 65_536;

enum Weights {
    Gguf(#[allow(dead_code)] Gguf),
    Original(#[allow(dead_code)] Safetensors),
}

pub struct Eyes {
    patch: Vec<T>,
    patch_bias: T,
    blocks: Vec<Block>,
    last: W,
    join1: W,
    join2: W,
    heads: i64,
    /// A square of learned numbers for where a point is, `grid` on a side.
    table: Vec<f32>,
    grid: usize,
    _weights: Weights,
    be: Arc<Backends>,
}

/// What was seen: one row of numbers for each word, `wide` x `high` words.
pub struct Seen {
    pub rows: Vec<f32>,
    pub wide: usize,
    pub high: usize,
}

impl Eyes {
    pub fn load(path: &Path, be: Arc<Backends>) -> Result<Eyes, LoadError> {
        let original = path.extension().is_some_and(|e| e == "safetensors");
        if original {
            let w = Safetensors::load(path, &be, |n| n.starts_with("model.visual."))?;
            let t = |n: &str| w.tensor(&format!("model.visual.{n}"));
            let p = |n: &str| Ok::<W, LoadError>((t(&format!("{n}.weight"))?, t(&format!("{n}.bias"))?));
            let blocks = (0..).take_while(|n| t(&format!("blocks.{n}.norm1.weight")).is_ok());
            let blocks = blocks.map(|n| {
                let b = |x: &str| p(&format!("blocks.{n}.{x}"));
                Ok(Block { norm1: b("norm1")?, qkv: vec![b("attn.qkv")?], out: b("attn.proj")?, norm2: b("norm2")?, up: b("mlp.linear_fc1")?, down: b("mlp.linear_fc2")? })
            });
            let blocks = blocks.collect::<Result<Vec<_>, LoadError>>()?;
            let patch = p("patch_embed.proj")?;
            // The file does not say how many heads there are.
            let parts = (vec![patch.0], patch.1, blocks, p("merger.norm")?, p("merger.linear_fc1")?, p("merger.linear_fc2")?, t("pos_embed.weight")?);
            return Self::new(parts, 0, Weights::Original(w), be);
        }
        let w = Gguf::load(path, &be)?;
        if w.str_or("clip.projector_type", "") != "qwen3vl_merger" {
            return Err(LoadError(format!("{} is not the picture part of a Qwen3.5 model", path.display())));
        }
        let t = |n: &str| w.tensor(n);
        let p = |n: &str| Ok::<W, LoadError>((t(&format!("{n}.weight"))?, t(&format!("{n}.bias"))?));
        let blocks = (0..w.u32_or("clip.vision.block_count", 0)).map(|n| {
            let b = |x: &str| p(&format!("v.blk.{n}.{x}"));
            Ok(Block { norm1: b("ln1")?, qkv: vec![b("attn_qkv")?], out: b("attn_out")?, norm2: b("ln2")?, up: b("ffn_up")?, down: b("ffn_down")? })
        });
        let blocks = blocks.collect::<Result<Vec<_>, LoadError>>()?;
        let parts = (vec![t("v.patch_embd.weight")?, t("v.patch_embd.weight.1")?], t("v.patch_embd.bias")?, blocks, p("v.post_ln")?, p("mm.0")?, p("mm.2")?, t("v.position_embd.weight")?);
        let heads = w.u32_or("clip.vision.attention.head_count", 0) as i64;
        Self::new(parts, heads, Weights::Gguf(w), be)
    }

    #[allow(clippy::type_complexity)]
    fn new((patch, patch_bias, blocks, last, join1, join2, places): (Vec<T>, T, Vec<Block>, W, W, W, T), heads: i64, w: Weights, be: Arc<Backends>) -> Result<Eyes, LoadError> {
        let (width, count) = (Ctx::ne(places, 0), Ctx::ne(places, 1) as usize);
        let heads = if heads > 0 { heads } else if width == 1152 { 16 } else { width / 64 };
        let grid = count.isqrt();
        if grid * grid != count || blocks.is_empty() || Ctx::ne(join1.0, 0) != width * (JOIN * JOIN) as i64 {
            return Err(LoadError("this picture part is built differently from Qwen3.5's".into()));
        }
        let mut table = vec![0.0; width as usize * count];
        unsafe {
            if (*places).type_ == sys::GGML_TYPE_F16 {
                let mut half = vec![0u16; table.len()];
                download(places, &mut half, 0);
                sys::ggml_fp16_to_fp32_row(half.as_ptr(), table.as_mut_ptr(), half.len() as i64);
            } else {
                download(places, &mut table, 0);
            }
        }
        Ok(Eyes { patch, patch_bias, blocks, last, join1, join2, heads, table, grid, _weights: w, be })
    }

    /// How wide the rows are that it gives. It must be the width of the language model.
    pub fn width(&self) -> usize {
        Ctx::ne(self.join2.0, 1) as usize
    }

    /// The size a picture is brought to: whole words each way, and no more points than `most`.
    pub fn fit(wide: usize, high: usize, most: usize) -> Result<(usize, usize), String> {
        let (w, h, unit) = (wide as f64, high as f64, (SIDE * JOIN) as f64);
        if w.max(h) / w.min(h) > 200.0 {
            return Err("this picture is far too long and thin".into());
        }
        // Python rounds halves to the even number.
        let (mut a, mut b) = ((w / unit).round_ties_even() * unit, (h / unit).round_ties_even() * unit);
        if a * b > most as f64 {
            let s = (w * h / most as f64).sqrt();
            (a, b) = (((w / s / unit).floor() * unit).max(unit), ((h / s / unit).floor() * unit).max(unit));
        } else if a * b < SMALLEST as f64 {
            let s = (SMALLEST as f64 / (w * h)).sqrt();
            (a, b) = ((w * s / unit).ceil() * unit, (h * s / unit).ceil() * unit);
        }
        Ok((a as usize, b as usize))
    }

    pub fn see(&self, p: &Picture, most: usize) -> Result<Seen, String> {
        let (wide, high) = Self::fit(p.wide, p.high, most)?;
        let p = p.resized(wide, high, Smooth::Bicubic);
        let (w, h) = (wide / SIDE, high / SIDE);
        let (n, width) = (w * h, Ctx::ne(self.last.0, 0) as usize);
        // Two kernels for two moments of a film, or one for both. A still picture is the same moment twice.
        let times = if self.patch.len() == 1 { 2 } else { 1 };
        let (mut squares, mut where_, mut at) = (Vec::with_capacity(n * SIDE * SIDE * 3 * times), vec![0i32; n * 4], Vec::with_capacity(n * width));
        // The four squares of a word come one after the other.
        for k in 0..n {
            let (word, inside) = (k / (JOIN * JOIN), k % (JOIN * JOIN));
            let (row, col) = (word / (w / JOIN) * JOIN + inside / JOIN, word % (w / JOIN) * JOIN + inside % JOIN);
            p.square(col * SIDE, row * SIDE, SIDE, times, &mut squares);
            for (part, x) in [row, col, row, col].into_iter().enumerate() {
                where_[part * n + k] = x as i32;
            }
            self.place(row, h, col, w, width, &mut at);
        }
        let mut g = Staged::new(4 << 20, 4096);
        let (i_squares, i_where, i_at, out) = {
            let c = &g.ctx;
            let points = (SIDE * SIDE * 3 * times) as i64;
            let squares = c.t2(sys::GGML_TYPE_F32, points, n as i64);
            let places = c.t1(sys::GGML_TYPE_I32, n as i64 * 4);
            let at = c.t2(sys::GGML_TYPE_F32, width as i64, n as i64);
            [squares, places, at].into_iter().for_each(set_input);
            let x = self.patch.iter().map(|k| c.linear(squares, c.reshape2(*k, points, width as i64), None)).reduce(|a, b| c.add(a, b)).expect("there is one");
            let x = c.add(c.add(x, self.patch_bias), at);
            let x = norm(c, run(c, x, &self.blocks, self.heads, Some(places)), self.last);
            let x = c.reshape2(x, (width * JOIN * JOIN) as i64, (n / (JOIN * JOIN)) as i64);
            let x = line(c, unsafe { sys::ggml_gelu_erf(c.0, line(c, x, self.join1)) }, self.join2);
            set_output(x);
            (squares, places, at, x)
        };
        g.expand(out);
        ready(&mut g, self.be.main());
        upload(i_squares, &squares, 0);
        upload(i_where, &where_, 0);
        upload(i_at, &at, 0);
        g.compute(self.be.main());
        let mut rows = vec![0.0; n / (JOIN * JOIN) * self.width()];
        download(out, &mut rows, 0);
        Ok(Seen { rows, wide: w / JOIN, high: h / JOIN })
    }

    /// The learned numbers for a point, between the four nearest of the table: its corners are the picture's.
    fn place(&self, row: usize, rows: usize, col: usize, cols: usize, width: usize, out: &mut Vec<f32>) {
        let along = |k: usize, n: usize| {
            let x = if n > 1 { k as f32 * (self.grid - 1) as f32 / (n - 1) as f32 } else { 0.0 };
            let a = (x as usize).min(self.grid - 1);
            (a, (a + 1).min(self.grid - 1), x - a as f32)
        };
        let ((r0, r1, r), (c0, c1, c)) = (along(row, rows), along(col, cols));
        let t = |row: usize, col: usize| &self.table[(row * self.grid + col) * width..][..width];
        let (a, b, d, e) = (t(r0, c0), t(r0, c1), t(r1, c0), t(r1, c1));
        out.extend((0..width).map(|k| (a[k] * (1.0 - c) + b[k] * c) * (1.0 - r) + (d[k] * (1.0 - c) + e[k] * c) * r));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_are_those_of_the_reference() {
        // From transformers' smart_resize, which takes the height first.
        for ((w, h, most), want) in [((1280, 720, 16_777_216), (1280, 704)), ((640, 360, 16_777_216), (640, 352)), ((1280, 720, 230_400), (640, 352)), ((100, 100, 1 << 24), (256, 256)), ((224, 224, 1 << 24), (256, 256))] {
            assert_eq!(Eyes::fit(w, h, most).unwrap(), want, "{w}x{h}");
        }
        assert!(Eyes::fit(8000, 8, 1 << 20).is_err());
    }
}
