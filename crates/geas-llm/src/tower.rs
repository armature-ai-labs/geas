// SPDX-License-Identifier: Apache-2.0
//! The blocks that Qwen's picture network and both of SigLIP2's networks are made of: everything looks at
//! everything, then each point is worked on by itself.

use std::ptr::null_mut;

use geas_ggml_sys as sys;
use geas_vla::ggml::{Ctx, Staged, T};

pub const EPS: f32 = 1e-6;
/// Weight and bias.
pub type W = (T, T);

pub struct Block {
    pub norm1: W,
    /// Three, or one that holds all three.
    pub qkv: Vec<W>,
    pub out: W,
    pub norm2: W,
    pub up: W,
    pub down: W,
}

pub fn line(c: &Ctx, x: T, w: W) -> T {
    c.linear(x, w.0, Some(w.1))
}
pub fn norm(c: &Ctx, x: T, w: W) -> T {
    c.layer_norm(x, w.0, w.1, EPS)
}

/// `x` is [width, n]. `places`, for each point its row and column twice over, turns the queries and keys by where
/// they are.
pub fn run(c: &Ctx, mut x: T, blocks: &[Block], heads: i64, places: Option<T>) -> T {
    let (width, n) = (Ctx::ne(x, 0), Ctx::ne(x, 1));
    let head = width / heads;
    for b in blocks {
        let h = norm(c, x, b.norm1);
        let three: Vec<T> = match b.qkv.as_slice() {
            [all] => {
                let all = line(c, h, *all);
                (0..3).map(|k| c.view3(all, head, heads, n, head as usize * 4, width as usize * 12, (k * width) as usize * 4)).collect()
            }
            three => three.iter().map(|w| c.reshape3(line(c, h, *w), head, heads, n)).collect(),
        };
        let turn = |x: T| match places {
            Some(p) => {
                let mut parts = [(head / 4) as i32; 4];
                unsafe { sys::ggml_rope_multi(c.0, c.cont(x), p, null_mut(), (head / 2) as i32, parts.as_mut_ptr(), sys::GGML_ROPE_TYPE_VISION as i32, 32768, 1e4, 1.0, 0.0, 1.0, 32.0, 1.0) }
            }
            None => x,
        };
        x = c.add(attend(c, turn(three[0]), turn(three[1]), three[2], b.out), x);
        let h = norm(c, x, b.norm2);
        x = c.add(line(c, c.gelu(line(c, h, b.up)), b.down), x);
    }
    x
}

/// Each [width of a head, heads, n].
pub fn attend(c: &Ctx, q: T, k: T, v: T, out: W) -> T {
    let (head, heads, n) = (Ctx::ne(q, 0), Ctx::ne(q, 1), Ctx::ne(q, 2));
    let side = |x: T| c.cont(c.permute(x, 0, 2, 1, 3));
    let half = |x: T| c.cast(side(x), sys::GGML_TYPE_F16);
    let h = c.flash_attn(side(q), half(k), half(v), None, 1.0 / (head as f32).sqrt());
    line(c, c.reshape2(h, head * heads, n), out)
}

/// Gets a finished graph ready to run.
pub fn ready(g: &mut Staged, on: sys::ggml_backend_t) {
    if let Err(e) = g.check(on) {
        panic!("this device cannot do {e}");
    }
    g.alloc_simple(on);
}
