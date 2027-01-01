// SPDX-License-Identifier: Apache-2.0
//! SigLIP2 (Google, Apache-2.0): a picture and a few words become two lists of numbers that are alike when the words
//! fit the picture. For finding a picture by words. From the original files, base size, 224 points.

use std::path::Path;
use std::sync::Arc;

use geas_ggml_sys as sys;
use geas_vla::ggml::{download, set_input, set_output, upload, Backends, Ctx, Staged, T};
use geas_vla::gguf::LoadError;
use geas_vla::safetensors::Safetensors;

use crate::picture::{Picture, Smooth};
use crate::spm::Pieces;
use crate::tower::{attend, line, norm, ready, run, Block, W};

/// Every text is this long to it; the rest is filled up, and it has learned to look past that.
const LONGEST: usize = 64;
/// Numbers in each head, in all sizes but the largest.
const HEAD: i64 = 64;

pub struct Siglip {
    patch: W,
    at: T,
    seeing: Vec<Block>,
    seen: W,
    /// One question to the whole picture, and its answer worked on once more.
    probe: T,
    ask: Block,
    words: T,
    word_at: T,
    reading: Vec<Block>,
    read: W,
    last: W,
    side: usize,
    grid: usize,
    pieces: Pieces,
    _weights: Safetensors,
    be: Arc<Backends>,
    /// Goes with every vector, so that those of two models are never compared.
    pub name: String,
}

impl Siglip {
    /// `folder` holds `model.safetensors` and `tokenizer.model`, as Google publishes them.
    pub fn load(folder: &Path, be: Arc<Backends>) -> Result<Siglip, LoadError> {
        let pieces = Pieces::load(&folder.join("tokenizer.model")).map_err(LoadError)?;
        let w = Safetensors::load(&folder.join("model.safetensors"), &be, |n| !n.starts_with("logit_"))?;
        let p = |n: &str| Ok::<W, LoadError>((w.tensor(&format!("{n}.weight"))?, w.tensor(&format!("{n}.bias"))?));
        let blocks = |side: &str| {
            let all = (0..).map(|n| format!("{side}.encoder.layers.{n}")).take_while(|b| w.tensor(&format!("{b}.layer_norm1.weight")).is_ok());
            let all = all.map(|b| {
                let b = |x: &str| p(&format!("{b}.{x}"));
                let qkv = vec![b("self_attn.q_proj")?, b("self_attn.k_proj")?, b("self_attn.v_proj")?];
                Ok(Block { norm1: b("layer_norm1")?, qkv, out: b("self_attn.out_proj")?, norm2: b("layer_norm2")?, up: b("mlp.fc1")?, down: b("mlp.fc2")? })
            });
            all.collect::<Result<Vec<_>, LoadError>>()
        };
        let patch = p("vision_model.embeddings.patch_embedding")?;
        let at = w.tensor("vision_model.embeddings.position_embedding.weight")?;
        let h = |x: &str| p(&format!("vision_model.head.{x}"));
        let three = (w.tensor("vision_model.head.attention.in_proj_weight")?, w.tensor("vision_model.head.attention.in_proj_bias")?);
        let norm2 = h("layernorm")?;
        let mut me = Siglip {
            side: Ctx::ne(patch.0, 0) as usize,
            grid: (Ctx::ne(at, 1) as usize).isqrt(),
            patch,
            at,
            seeing: blocks("vision_model")?,
            seen: p("vision_model.post_layernorm")?,
            probe: w.tensor("vision_model.head.probe")?,
            ask: Block { norm1: norm2, qkv: vec![three], out: h("attention.out_proj")?, norm2, up: h("mlp.fc1")?, down: h("mlp.fc2")? },
            words: w.tensor("text_model.embeddings.token_embedding.weight")?,
            word_at: w.tensor("text_model.embeddings.position_embedding.weight")?,
            reading: blocks("text_model")?,
            read: p("text_model.final_layer_norm")?,
            last: p("text_model.head")?,
            pieces,
            _weights: w,
            be,
            name: String::new(),
        };
        let size = match Ctx::ne(me.at, 0) { 768 => "base", 1024 => "large", _ => "other" };
        me.name = format!("siglip2-{size}-patch{}-{}", me.side, me.side * me.grid);
        if me.seeing.is_empty() || me.reading.is_empty() || Ctx::ne(me.at, 1) as usize != me.grid * me.grid || Ctx::ne(me.word_at, 1) != LONGEST as i64 || Ctx::ne(me.at, 0) % HEAD != 0 {
            return Err(LoadError("this is not a SigLIP2 model of a size that this can run".into()));
        }
        Ok(me)
    }

    pub fn pieces(&self) -> &Pieces {
        &self.pieces
    }

    /// A list of length 1 for the picture.
    pub fn picture(&self, p: &Picture) -> Vec<f32> {
        let (n, side) = (self.grid, self.side);
        let p = p.resized(n * side, n * side, Smooth::Bilinear);
        let mut squares = Vec::with_capacity(n * n * side * side * 3);
        (0..n * n).for_each(|k| p.square(k % n * side, k / n * side, side, 1, &mut squares));
        let width = Ctx::ne(self.at, 0);
        let (points, count, heads) = ((side * side * 3) as i64, (n * n) as i64, width / HEAD);
        self.run(|c| {
            let i = c.t2(sys::GGML_TYPE_F32, points, count);
            let x = line(c, i, (c.reshape2(self.patch.0, points, width), self.patch.1));
            let x = norm(c, run(c, c.add(x, c.to_f32(self.at)), &self.seeing, heads, None), self.seen);
            // The question looks at every point.
            let q = c.to_f32(c.reshape2(self.probe, width, 1));
            let (w, b) = self.ask.qkv[0];
            let part = |k: i64, x: T| {
                let (row, k) = (width as usize * 2, (k * width) as usize);
                // The three are one below the other in the file.
                let w = unsafe { sys::ggml_view_2d(c.0, w, width, width, row, k * row) };
                c.reshape3(c.linear(x, w, Some(c.view1(b, width, k * 4))), HEAD, heads, Ctx::ne(x, 1))
            };
            let h = attend(c, part(0, q), part(1, x), part(2, x), self.ask.out);
            let x = norm(c, h, self.ask.norm2);
            (i, c.add(h, line(c, c.gelu(line(c, x, self.ask.up)), self.ask.down)))
        }, &squares)
    }

    /// A list of length 1 for the words.
    pub fn words(&self, text: &str) -> Vec<f32> {
        // It was trained on small letters.
        let mut ids = self.pieces.encode(&text.to_lowercase());
        ids.truncate(LONGEST - 1);
        ids.push(self.pieces.end);
        ids.resize(LONGEST, self.pieces.pad);
        let ids: Vec<i32> = ids.into_iter().map(|i| i as i32).collect();
        let width = Ctx::ne(self.word_at, 0);
        self.run(|c| {
            let i = c.t1(sys::GGML_TYPE_I32, LONGEST as i64);
            let x = c.add(c.get_rows(self.words, i), c.to_f32(self.word_at));
            let x = norm(c, run(c, x, &self.reading, width / HEAD, None), self.read);
            (i, line(c, c.view1(x, width, (LONGEST - 1) * width as usize * 4), self.last))
        }, &ids)
    }

    fn run<V: Copy>(&self, build: impl FnOnce(&Ctx) -> (T, T), input: &[V]) -> Vec<f32> {
        let mut g = Staged::new(4 << 20, 4096);
        let (i, out) = build(&g.ctx);
        set_input(i);
        set_output(out);
        g.expand(out);
        ready(&mut g, self.be.main());
        upload(i, input, 0);
        g.compute(self.be.main());
        let mut v = vec![0.0f32; Ctx::ne(out, 0) as usize];
        download(out, &mut v, 0);
        let l = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter_mut().for_each(|x| *x /= l);
        v
    }
}
