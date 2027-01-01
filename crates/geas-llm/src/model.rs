// SPDX-License-Identifier: Apache-2.0
//! The Qwen3.5 network. Three of every four layers carry a fixed-size state forward (a gated delta net); the
//! fourth looks back at every word (attention). The layer order and names follow llama.cpp's qwen35 (MIT).
//!
//! Because of the carried state the text cannot simply be cut back to an earlier point, as with attention alone.
//! So the state is kept at a few earlier points ([`Llm::keep`]) and brought back from there.

use std::path::Path;
use std::ptr::null_mut;
use std::sync::Arc;

use geas_ggml_sys as sys;
use geas_vla::ggml::{download, set_input, set_output, upload, Backends, Ctx, Staged, T};
use geas_vla::gguf::{Gguf, LoadError};

/// Words read at once.
const CHUNK: usize = 512;
/// Attention looks at this many words more than there are, so that the graph for the next word can be used again.
const ROOM: usize = 256;

#[derive(Clone, Debug)]
pub struct Shape {
    pub layers: usize,
    pub words: usize,
    width: i64,
    heads: i64,
    kv_heads: i64,
    head: i64,
    rope_dims: i32,
    rope_base: f32,
    eps: f32,
    attention_every: usize,
    /// The delta net: convolution length, width of a head, heads for keys and for values.
    conv: i64,
    dn_head: i64,
    dn_keys: i64,
    dn_values: i64,
}

enum Mixer {
    Attention { q: T, k: T, v: T, out: T, q_norm: T, k_norm: T, keys: T, values: T },
    Delta { qkv: T, gate: T, conv: T, a: T, dt: T, alpha: T, beta: T, norm: T, out: T, past: T, state: T },
}
struct Layer {
    norm: T,
    mixer: Mixer,
    ffn_norm: T,
    gate: T,
    up: T,
    down: T,
}

/// What to read: words, or what the eyes made of a picture, one row of numbers for each word it takes.
enum Feed<'a> {
    Words(&'a [u32]),
    /// The rows, and for each the time, row and column where it is.
    Picture(&'a [f32], &'a [[i32; 3]]),
}

struct Graph {
    g: Staged,
    n: usize,
    seen: usize,
    /// Words, or rows of numbers.
    input: T,
    /// Where each one is kept, and where it is in the text. The two part after a picture, which takes up less of the
    /// text than it has words.
    rows: T,
    places: T,
    mask: T,
    logits: T,
}

/// Memory that stays on the device between steps.
struct Store {
    _ctx: Ctx,
    buf: sys::ggml_backend_buffer_t,
}
impl Drop for Store {
    fn drop(&mut self) {
        unsafe { sys::ggml_backend_buffer_free(self.buf) }
    }
}

pub struct Llm {
    // Dropped in this order: graphs, memory, weights, devices.
    next: Option<Graph>,
    layers: Vec<Layer>,
    embed: T,
    norm: T,
    output: T,
    /// For each kept point, a copy of every carried state.
    kept: Vec<Vec<(T, T)>>,
    _store: Store,
    _weights: Arc<Gguf>,
    pub be: Arc<Backends>,
    pub shape: Shape,
    /// Most words it can hold.
    pub room: usize,
    /// Words held now.
    pub at: usize,
    /// Where the next word is in the text.
    place: usize,
    logits: Vec<f32>,
}

// One owner, one thread at a time: ggml's pointers are not tied to the thread that made them.
unsafe impl Send for Llm {}

/// Whether this engine has the network the file is for.
pub fn can_run(g: &Gguf) -> bool {
    g.str_or("general.architecture", "") == "qwen35"
}

impl Llm {
    /// `room`: most words it can hold. `points`: how many earlier points it can go back to.
    pub fn load(path: &Path, room: usize, points: usize, cpu: bool) -> Result<Self, LoadError> {
        let be = Arc::new(Backends::new(cpu));
        let g = Arc::new(Gguf::load(path, &be)?);
        Self::with(path, g, be, room, points)
    }

    /// A second one that has read nothing yet and uses the same weights.
    pub fn beside(&self, room: usize, points: usize) -> Result<Self, LoadError> {
        Self::with(Path::new("the model"), self._weights.clone(), self.be.clone(), room, points)
    }

    fn with(path: &Path, g: Arc<Gguf>, be: Arc<Backends>, room: usize, points: usize) -> Result<Self, LoadError> {
        if !can_run(&g) {
            let arch = g.str_or("general.architecture", "");
            return Err(LoadError(format!("{} is a {arch} model. This engine runs Qwen3.5 (qwen35) only", path.display())));
        }
        let u = |k: &str| match g.u32_or(&format!("qwen35.{k}"), 0) {
            0 => Err(LoadError(format!("the model file does not say qwen35.{k}"))),
            n => Ok(n as i64),
        };
        let s = Shape {
            layers: u("block_count")? as usize,
            words: 0,
            width: u("embedding_length")?,
            heads: u("attention.head_count")?,
            kv_heads: u("attention.head_count_kv")?,
            head: u("attention.key_length")?,
            rope_dims: u("rope.dimension_count")? as i32,
            rope_base: g.f32_or("qwen35.rope.freq_base", 1e7),
            eps: g.f32_or("qwen35.attention.layer_norm_rms_epsilon", 1e-6),
            attention_every: u("full_attention_interval")? as usize,
            conv: u("ssm.conv_kernel")?,
            dn_head: u("ssm.state_size")?,
            dn_keys: u("ssm.group_count")?,
            dn_values: u("ssm.time_step_rank")?,
        };
        let room = room.next_multiple_of(ROOM);
        let ctx = Ctx::new(64 * 1024 + (points + 1) * s.layers * 1024);
        let conv_width = s.dn_head * (2 * s.dn_keys + s.dn_values);
        let (past, state) = ((s.conv - 1) * conv_width, s.dn_head * s.dn_head * s.dn_values);
        let mut layers = Vec::new();
        for n in 0..s.layers {
            let t = |name: &str| g.tensor(&format!("blk.{n}.{name}"));
            let mixer = if (n + 1).is_multiple_of(s.attention_every) {
                let kv = || ctx.t2(sys::GGML_TYPE_F16, s.head * s.kv_heads, room as i64);
                Mixer::Attention {
                    q: t("attn_q.weight")?, k: t("attn_k.weight")?, v: t("attn_v.weight")?, out: t("attn_output.weight")?,
                    q_norm: t("attn_q_norm.weight")?, k_norm: t("attn_k_norm.weight")?, keys: kv(), values: kv(),
                }
            } else {
                Mixer::Delta {
                    qkv: t("attn_qkv.weight")?, gate: t("attn_gate.weight")?, conv: t("ssm_conv1d.weight")?, a: t("ssm_a")?, dt: t("ssm_dt.bias")?,
                    alpha: t("ssm_alpha.weight")?, beta: t("ssm_beta.weight")?, norm: t("ssm_norm.weight")?, out: t("ssm_out.weight")?,
                    past: ctx.t1(sys::GGML_TYPE_F32, past), state: ctx.t1(sys::GGML_TYPE_F32, state),
                }
            };
            layers.push(Layer {
                norm: t("attn_norm.weight")?, mixer, ffn_norm: t("post_attention_norm.weight")?,
                gate: t("ffn_gate.weight")?, up: t("ffn_up.weight")?, down: t("ffn_down.weight")?,
            });
        }
        let kept = (0..points)
            .map(|_| {
                let new = |x: &T| ctx.t1(sys::GGML_TYPE_F32, Ctx::ne(*x, 0));
                layers.iter().filter_map(|l| if let Mixer::Delta { past, state, .. } = &l.mixer { Some((new(past), new(state))) } else { None }).collect()
            })
            .collect();
        let buf = unsafe { sys::ggml_backend_alloc_ctx_tensors_from_buft(ctx.0, sys::ggml_backend_get_default_buffer_type(be.main())) };
        if buf.is_null() {
            return Err(LoadError("there is not enough memory for the conversation".into()));
        }
        let embed = g.tensor("token_embd.weight")?;
        let mut me = Self {
            next: None,
            layers,
            embed,
            norm: g.tensor("output_norm.weight")?,
            // Small ones use the same table both ways.
            output: g.tensor("output.weight").unwrap_or(embed),
            kept,
            _store: Store { _ctx: ctx, buf },
            shape: Shape { words: Ctx::ne(embed, 1) as usize, ..s },
            _weights: g,
            be,
            room,
            at: 0,
            place: 0,
            logits: Vec::new(),
        };
        me.clear();
        Ok(me)
    }

    /// How many numbers stand for a word.
    pub fn width(&self) -> usize {
        self.shape.width as usize
    }

    pub fn points(&self) -> usize {
        self.kept.len()
    }

    /// Forget all text.
    pub fn clear(&mut self) {
        unsafe { sys::ggml_backend_buffer_clear(self._store.buf, 0) };
        (self.at, self.place) = (0, 0);
    }

    fn states(&self) -> impl Iterator<Item = (T, T)> + '_ {
        self.layers.iter().filter_map(|l| if let Mixer::Delta { past, state, .. } = &l.mixer { Some((*past, *state)) } else { None })
    }

    /// Keep this point in place `n`.
    pub fn keep(&self, n: usize) {
        for ((p, s), (kp, ks)) in self.states().zip(&self.kept[n]) {
            unsafe {
                sys::ggml_backend_tensor_copy(p, *kp);
                sys::ggml_backend_tensor_copy(s, *ks);
            }
        }
    }

    /// Go back to the point kept in place `n`, when `at` words were held. Attention's own memory of the words
    /// before it is still there. Only for text without pictures.
    pub fn back(&mut self, n: usize, at: usize) {
        for ((p, s), (kp, ks)) in self.states().zip(&self.kept[n]) {
            unsafe {
                sys::ggml_backend_tensor_copy(*kp, p);
                sys::ggml_backend_tensor_copy(*ks, s);
            }
        }
        (self.at, self.place) = (at, at);
    }

    /// Read on. Returns how much it expects each word next. `between` is asked before every chunk; false ends it.
    pub fn read(&mut self, tokens: &[u32], mut between: impl FnMut() -> bool) -> Option<&mut Vec<f32>> {
        assert!(!tokens.is_empty() && self.at + tokens.len() <= self.room, "the caller checks that it fits");
        for part in tokens.chunks(CHUNK) {
            if !between() {
                return None;
            }
            self.step(Feed::Words(part));
        }
        Some(&mut self.logits)
    }

    /// Read a picture: `rows` is what the eyes gave, `wide` x `high` words of it.
    pub fn read_picture(&mut self, rows: &[f32], wide: usize, high: usize) {
        let width = self.shape.width as usize;
        assert!(rows.len() == wide * high * width && self.at + wide * high <= self.room, "the caller checks that it fits");
        let p = self.place as i32;
        let places: Vec<[i32; 3]> = (0..wide * high).map(|k| [p, p + (k / wide) as i32, p + (k % wide) as i32]).collect();
        for (rows, places) in rows.chunks(CHUNK * width).zip(places.chunks(CHUNK)) {
            self.step(Feed::Picture(rows, places));
        }
        self.place = p as usize + wide.max(high);
    }

    fn step(&mut self, feed: Feed) {
        let (n, picture) = match &feed {
            Feed::Words(w) => (w.len(), false),
            Feed::Picture(_, p) => (p.len(), true),
        };
        let seen = (self.at + n).next_multiple_of(ROOM);
        let g = match self.next.take() {
            Some(g) if g.n == n && g.seen == seen && !picture => g,
            _ => self.graph(n, seen, picture),
        };
        upload(g.rows, &(self.at..self.at + n).map(|p| p as i32).collect::<Vec<_>>(), 0);
        match feed {
            Feed::Words(w) => {
                upload(g.input, &w.iter().map(|t| *t as i32).collect::<Vec<_>>(), 0);
                upload(g.places, &(self.place..self.place + n).map(|p| p as i32).collect::<Vec<_>>(), 0);
                self.place += n;
            }
            Feed::Picture(rows, places) => {
                upload(g.input, rows, 0);
                let all: Vec<i32> = (0..3).flat_map(|k| places.iter().map(move |p| p[k])).chain(std::iter::repeat_n(0, n)).collect();
                upload(g.places, &all, 0);
            }
        }
        // Half-precision 0 and minus infinity: a word sees itself and those before it.
        let mut mask = vec![0xFC00u16; seen * n];
        for (k, row) in mask.chunks_exact_mut(seen).enumerate() {
            row[..self.at + k + 1].fill(0);
        }
        upload(g.mask, &mask, 0);
        g.g.compute(self.be.main());
        self.logits.resize(self.shape.words, 0.0);
        download(g.logits, &mut self.logits, 0);
        self.at += n;
        if n == 1 && !picture {
            self.next = Some(g);
        }
    }

    fn graph(&self, n: usize, seen: usize, picture: bool) -> Graph {
        let s = &self.shape;
        let mut g = Staged::new(8 * 1024 * 1024, 4096);
        let (input, rows, places, mask, last) = {
            let c = &g.ctx;
            let count = n as i64;
            let input = if picture { c.t2(sys::GGML_TYPE_F32, s.width, count) } else { c.t1(sys::GGML_TYPE_I32, count) };
            let rows = c.t1(sys::GGML_TYPE_I32, count);
            let places = c.t1(sys::GGML_TYPE_I32, if picture { 4 * count } else { count });
            let mask = c.t2(sys::GGML_TYPE_F16, seen as i64, count);
            [input, rows, places, mask].into_iter().for_each(set_input);
            let mut x = if picture { input } else { c.get_rows(self.embed, input) };
            for l in &self.layers {
                let h = self.rms(c, x, l.norm);
                let h = match &l.mixer {
                    Mixer::Attention { .. } => self.attention(&g, l, h, (rows, places), mask, count, seen as i64),
                    Mixer::Delta { .. } => self.delta(&g, l, h, count),
                };
                x = c.add(h, x);
                let h = self.rms(c, x, l.ffn_norm);
                let h = c.mul(c.silu(c.linear(h, l.gate, None)), c.linear(h, l.up, None));
                x = c.add(c.linear(h, l.down, None), x);
            }
            let x = unsafe { sys::ggml_view_2d(c.0, x, s.width, 1, s.width as usize * 4, s.width as usize * 4 * (n - 1)) };
            let last = c.linear(self.rms(c, x, self.norm), self.output, None);
            set_output(last);
            (input, rows, places, mask, last)
        };
        g.expand(last);
        let main = self.be.main();
        if let Err(e) = g.check(main) {
            panic!("{} cannot do {e}", self.be.name);
        }
        g.alloc_simple(main);
        Graph { g, n, seen, input, rows, places, mask, logits: last }
    }

    fn rms(&self, c: &Ctx, x: T, w: T) -> T {
        c.mul(c.rms_norm(x, self.shape.eps), w)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(&self, g: &Staged, l: &Layer, x: T, (rows, places): (T, T), mask: T, n: i64, seen: i64) -> T {
        let Mixer::Attention { q, k, v, out, q_norm, k_norm, keys, values } = &l.mixer else { unreachable!() };
        let (c, s) = (&g.ctx, &self.shape);
        let wide = s.head as usize * 4;
        // The query comes with a gate next to it, head by head.
        let both = c.linear(x, *q, None);
        let side = |at: usize| c.view3(both, s.head, s.heads, n, 2 * wide, 2 * wide * s.heads as usize, at);
        // In a picture, time, row and column each turn every third pair of numbers.
        let rope = |x: T| unsafe {
            if Ctx::ne(places, 0) != n {
                let pairs = s.rope_dims / 2;
                let mut parts = [(pairs + 2) / 3, (pairs + 1) / 3, pairs / 3, 0];
                return sys::ggml_rope_multi(c.0, x, places, null_mut(), s.rope_dims, parts.as_mut_ptr(), sys::GGML_ROPE_TYPE_IMROPE as i32, 0, s.rope_base, 1.0, 0.0, 1.0, 32.0, 1.0);
            }
            sys::ggml_rope_ext(c.0, x, places, null_mut(), s.rope_dims, sys::GGML_ROPE_TYPE_NEOX as i32, 0, s.rope_base, 1.0, 0.0, 1.0, 32.0, 1.0)
        };
        let query = rope(self.rms(c, side(0), *q_norm));
        let key = rope(self.rms(c, c.reshape3(c.linear(x, *k, None), s.head, s.kv_heads, n), *k_norm));
        let value = c.linear(x, *v, None);
        let keep = |to: T, x: T| {
            let all = unsafe { sys::ggml_set_rows(c.0, to, c.reshape2(x, s.head * s.kv_heads, n), rows) };
            let row = s.head as usize * 2;
            c.permute(c.view3(all, s.head, s.kv_heads, seen, row, row * s.kv_heads as usize, 0), 0, 2, 1, 3)
        };
        let h = c.flash_attn(c.permute(query, 0, 2, 1, 3), keep(*keys, key), keep(*values, value), Some(mask), 1.0 / (s.head as f32).sqrt());
        let h = c.mul(c.reshape3(h, s.head, s.heads, n), unsafe { sys::ggml_sigmoid(c.0, side(wide)) });
        c.linear(c.reshape2(h, s.head * s.heads, n), *out, None)
    }

    fn delta(&self, g: &Staged, l: &Layer, x: T, n: i64) -> T {
        let Mixer::Delta { qkv, gate, conv, a, dt, alpha, beta, norm, out, past, state } = &l.mixer else { unreachable!() };
        let (c, s) = (&g.ctx, &self.shape);
        let f = 4usize;
        let width = Ctx::ne(*conv, 1);
        // Each value looks at the three before it too.
        let before = c.reshape2(*past, s.conv - 1, width);
        let line = unsafe { sys::ggml_concat(c.0, before, c.cont(c.transpose(c.linear(x, *qkv, None))), 0) };
        let row = (s.conv - 1 + n) as usize * f;
        let tail = unsafe { sys::ggml_view_2d(c.0, line, s.conv - 1, width, row, n as usize * f) };
        g.expand(c.cpy(tail, before));
        let line = c.reshape3(line, s.conv - 1 + n, width, 1);
        let mixed = c.silu(unsafe { sys::ggml_ssm_conv(c.0, line, c.to_f32(*conv)) });
        let step = width as usize * f;
        let heads = |count: i64, at: i64| unsafe { sys::ggml_view_4d(c.0, mixed, s.dn_head, count, n, 1, s.dn_head as usize * f, step, step * n as usize, (at * s.dn_head) as usize * f) };
        // Length one: the root mean square norm, divided by the square root of the width.
        let unit = |x: T| c.scale(c.rms_norm(x, s.eps / s.dn_head as f32), 1.0 / (s.dn_head as f32).sqrt());
        let (q, k, v) = (unit(heads(s.dn_keys, 0)), unit(heads(s.dn_keys, s.dn_keys)), heads(s.dn_values, 2 * s.dn_keys));
        let each = |x: T| c.reshape4(x, 1, s.dn_values, n, 1);
        let forget = unsafe { sys::ggml_softplus(c.0, c.add(c.linear(x, *alpha, None), *dt)) };
        let forget = each(c.mul(forget, *a));
        let write = each(unsafe { sys::ggml_sigmoid(c.0, c.linear(x, *beta, None)) });
        let held = c.reshape4(*state, s.dn_head, s.dn_head, s.dn_values, 1);
        let none = null_mut();
        let both = unsafe { sys::ggml_gated_delta_net_ext(c.0, q, k, v, forget, write, held, none, none, none, none, false) };
        let size = (s.dn_head * s.dn_values * n) as usize * f;
        g.expand(c.cpy(c.view1(both, Ctx::ne(*state, 0), size), *state));
        let h = c.view3(both, s.dn_head, s.dn_values, n, s.dn_head as usize * f, (s.dn_head * s.dn_values) as usize * f, 0);
        let h = self.rms(c, h, *norm);
        let open = c.silu(c.reshape3(c.linear(x, *gate, None), s.dn_head, s.dn_values, n));
        c.linear(c.reshape2(c.mul(h, open), s.dn_head * s.dn_values, n), *out, None)
    }
}
