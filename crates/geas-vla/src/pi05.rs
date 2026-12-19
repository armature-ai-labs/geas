//! pi0.5 (Physical Intelligence) on ggml: SigLIP-So400m vision tower, PaliGemma (Gemma 2B) prefix,
//! Gemma 300M action expert with adaRMSNorm time conditioning, 10-step flow-matching Euler loop.
//!
//! Ported from QVAC `vla-ggml` pi05.cpp (Apache-2.0, Tether). Reads the GGUF its converter writes
//! (`convert_pi05_to_gguf.py`, `general.architecture = "pi05"`).
use crate::ggml::{download, set_input, set_output, upload, Backends, Ctx, Staged, T};
use crate::gguf::{Gguf, LoadError};
use geas_ggml_sys as sys;
use std::path::Path;
use std::time::Instant;

const F32: sys::ggml_type = sys::GGML_TYPE_F32;
const F16: sys::ggml_type = sys::GGML_TYPE_F16;
const I32: sys::ggml_type = sys::GGML_TYPE_I32;

#[derive(Clone, Debug)]
pub struct Hparams {
    pub image_size: usize,
    pub patch: usize,
    pub n_patches: usize,
    pub vis_hidden: usize,
    pub vis_heads: usize,
    pub vis_eps: f32,
    pub vlm_hidden: usize,
    pub vlm_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub exp_hidden: usize,
    pub exp_heads: usize,
    pub action_dim: usize,
    pub horizon: usize,
    pub max_tokens: usize,
    pub num_cameras: usize,
    pub cond_dim: usize,
    pub steps: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub min_period: f32,
    pub max_period: f32,
}

struct SiglipBlock { ln1_w: T, ln1_b: T, q_w: T, q_b: T, k_w: T, k_b: T, v_w: T, v_b: T, o_w: T, o_b: T, ln2_w: T, ln2_b: T, fc1_w: T, fc1_b: T, fc2_w: T, fc2_b: T }
struct GemmaBlock { attn_norm: T, q: T, k: T, v: T, o: T, ffw_norm: T, gate: T, up: T, down: T }
struct ExpertBlock { attn_ada_w: T, attn_ada_b: T, ffw_ada_w: T, ffw_ada_b: T, q: T, k: T, v: T, o: T, gate: T, up: T, down: T }

pub struct Pi05 {
    pub hp: Hparams,
    pub be: Backends,
    w: Gguf,
    patch_w: T, patch_b: T, pos_embed: T,
    vis: Vec<SiglipBlock>, post_ln_w: T, post_ln_b: T, head_w: T, head_b: T,
    embed: T, vlm: Vec<GemmaBlock>, vlm_final: T,
    exp: Vec<ExpertBlock>, exp_final_ada_w: T, exp_final_ada_b: T,
    action_in_w: T, action_in_b: T, action_out_w: T, action_out_b: T,
    time_in_w: T, time_in_b: T, time_out_w: T, time_out_b: T,
}

// The model owns its ggml contexts, buffers and backends outright; moving it to another thread is
// fine. It is not Sync: run one inference at a time (callers lock).
unsafe impl Send for Pi05 {}

/// Timings of one call, in milliseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing { pub vision_ms: f64, pub prefill_ms: f64, pub ode_ms: f64, pub total_ms: f64 }

/// Intermediate results kept for layer-by-layer checks against PyTorch.
#[derive(Default)]
pub struct Taps {
    /// Per camera, [n_patches, 2048] row-major: the vision tower after its projection head.
    pub vision: Vec<Vec<f32>>,
    /// [n_valid_tokens, 2048]: scaled token embeddings.
    pub lang: Vec<f32>,
    /// Per layer, [prefix_len, head_dim] (F32 copy of the F16 cache): RoPE'd keys and values.
    pub keys: Vec<Vec<f32>>,
    pub values: Vec<Vec<f32>>,
    /// [horizon, action_dim]: the velocity predicted at the first ODE step (t = 1).
    pub v_first: Vec<f32>,
}

pub struct Input<'a> {
    /// One CHW float image per camera, `3 * image_size * image_size`, values in [-1, 1].
    pub images: &'a [&'a [f32]],
    /// `max_tokens` token ids; the valid ones lead and are marked in `mask`.
    pub tokens: &'a [i32],
    pub mask: &'a [bool],
    /// [horizon, action_dim] start noise.
    pub noise: &'a [f32],
}

impl Pi05 {
    pub fn load(path: &Path, force_cpu: bool) -> Result<Self, LoadError> {
        let be = Backends::new(force_cpu);
        let w = Gguf::load(path, &be)?;
        let arch = w.str_or("general.architecture", "");
        if arch != "pi05" {
            return Err(LoadError(format!("expected general.architecture = pi05, got '{arch}'")));
        }
        let u = |k: &str, d: u32| w.u32_or(k, d) as usize;
        let image_size = u("pi05.image_resolution", 224);
        let hp = Hparams {
            image_size, patch: 14, n_patches: (image_size / 14) * (image_size / 14),
            vis_hidden: 1152, vis_heads: 16, vis_eps: 1e-6,
            vlm_hidden: u("pi05.vlm.hidden_size", 2048), vlm_heads: u("pi05.vlm.num_heads", 8),
            kv_heads: u("pi05.vlm.num_kv_heads", 1), head_dim: u("pi05.vlm.head_dim", 256),
            vocab: u("pi05.vocab_size", 257152),
            exp_hidden: u("pi05.expert.hidden_size", 1024), exp_heads: 8,
            action_dim: u("pi05.action_dim", 32), horizon: u("pi05.action_horizon", 50),
            max_tokens: u("pi05.max_token_len", 200), num_cameras: u("pi05.num_cameras", 3),
            cond_dim: 1024, steps: 10, eps: 1e-6, rope_base: 10000.0, min_period: 4e-3, max_period: 4.0,
        };
        let n_vis = u("pi05.vision.num_layers", 27);
        let n_vlm = u("pi05.vlm.num_layers", 18);
        let n_exp = u("pi05.expert.num_layers", 18);
        if n_vlm != n_exp || hp.kv_heads != 1 {
            return Err(LoadError(format!("unsupported geometry: vlm layers {n_vlm}, expert layers {n_exp}, kv heads {}", hp.kv_heads)));
        }
        let g = |n: String| w.tensor(&n);
        let mut vis = Vec::with_capacity(n_vis);
        for i in 0..n_vis {
            let b = format!("vision.blk.{i}");
            vis.push(SiglipBlock {
                ln1_w: g(format!("{b}.ln1.weight"))?, ln1_b: g(format!("{b}.ln1.bias"))?,
                q_w: g(format!("{b}.attn_q.weight"))?, q_b: g(format!("{b}.attn_q.bias"))?,
                k_w: g(format!("{b}.attn_k.weight"))?, k_b: g(format!("{b}.attn_k.bias"))?,
                v_w: g(format!("{b}.attn_v.weight"))?, v_b: g(format!("{b}.attn_v.bias"))?,
                o_w: g(format!("{b}.attn_out.weight"))?, o_b: g(format!("{b}.attn_out.bias"))?,
                ln2_w: g(format!("{b}.ln2.weight"))?, ln2_b: g(format!("{b}.ln2.bias"))?,
                fc1_w: g(format!("{b}.fc1.weight"))?, fc1_b: g(format!("{b}.fc1.bias"))?,
                fc2_w: g(format!("{b}.fc2.weight"))?, fc2_b: g(format!("{b}.fc2.bias"))?,
            });
        }
        let mut vlm = Vec::with_capacity(n_vlm);
        for i in 0..n_vlm {
            let b = format!("vlm.blk.{i}");
            vlm.push(GemmaBlock {
                attn_norm: g(format!("{b}.pre_attn_norm.scale"))?,
                q: g(format!("{b}.attn.q.weight"))?, k: g(format!("{b}.attn.k.weight"))?,
                v: g(format!("{b}.attn.v.weight"))?, o: g(format!("{b}.attn.o.weight"))?,
                ffw_norm: g(format!("{b}.pre_ffw_norm.scale"))?,
                gate: g(format!("{b}.mlp.gate.weight"))?, up: g(format!("{b}.mlp.up.weight"))?, down: g(format!("{b}.mlp.down.weight"))?,
            });
        }
        let mut exp = Vec::with_capacity(n_exp);
        for i in 0..n_exp {
            let b = format!("expert.blk.{i}");
            exp.push(ExpertBlock {
                attn_ada_w: g(format!("{b}.pre_attn_norm.ada.weight"))?, attn_ada_b: g(format!("{b}.pre_attn_norm.ada.bias"))?,
                ffw_ada_w: g(format!("{b}.pre_ffw_norm.ada.weight"))?, ffw_ada_b: g(format!("{b}.pre_ffw_norm.ada.bias"))?,
                q: g(format!("{b}.attn.q.weight"))?, k: g(format!("{b}.attn.k.weight"))?,
                v: g(format!("{b}.attn.v.weight"))?, o: g(format!("{b}.attn.o.weight"))?,
                gate: g(format!("{b}.mlp.gate.weight"))?, up: g(format!("{b}.mlp.up.weight"))?, down: g(format!("{b}.mlp.down.weight"))?,
            });
        }
        let exp_final_ada_w = g("expert.final_norm.ada.weight".into())?;
        let mod_dim = Ctx::ne(exp_final_ada_w, 1) as usize;
        if mod_dim != 3 * hp.exp_hidden || exp.iter().any(|b| Ctx::ne(b.attn_ada_w, 1) as usize != mod_dim || Ctx::ne(b.ffw_ada_w, 1) as usize != mod_dim) {
            return Err(LoadError("adaRMSNorm modulation width is not 3 x expert hidden".into()));
        }
        Ok(Pi05 {
            patch_w: g("vision.patch_embed.weight".into())?, patch_b: g("vision.patch_embed.bias".into())?,
            pos_embed: g("vision.pos_embed".into())?,
            post_ln_w: g("vision.post_ln.weight".into())?, post_ln_b: g("vision.post_ln.bias".into())?,
            head_w: g("vision.head.weight".into())?, head_b: g("vision.head.bias".into())?,
            embed: g("vlm.embed_tokens".into())?, vlm_final: g("vlm.final_norm.scale".into())?,
            exp_final_ada_w, exp_final_ada_b: g("expert.final_norm.ada.bias".into())?,
            action_in_w: g("proj.action_in.weight".into())?, action_in_b: g("proj.action_in.bias".into())?,
            action_out_w: g("proj.action_out.weight".into())?, action_out_b: g("proj.action_out.bias".into())?,
            time_in_w: g("proj.time_mlp_in.weight".into())?, time_in_b: g("proj.time_mlp_in.bias".into())?,
            time_out_w: g("proj.time_mlp_out.weight".into())?, time_out_b: g("proj.time_mlp_out.bias".into())?,
            vis, vlm, exp, hp, be, w,
        })
    }

    pub fn weight_bytes(&self) -> usize { self.w.weight_bytes() }

    // ── graph pieces ────────────────────────────────────────────────────

    /// SigLIP tower over `batch` images stacked on the conv batch axis. Out: [2048, n_patches, batch].
    fn vision_graph(&self, c: &Ctx, pixels: T) -> T {
        let hp = &self.hp;
        let x = c.conv2d(self.patch_w, pixels, hp.patch as i32);
        let (np, hid, batch) = (Ctx::ne(x, 0) * Ctx::ne(x, 1), Ctx::ne(x, 2), Ctx::ne(x, 3));
        let x = c.cont(c.transpose(c.reshape3(x, np, hid, batch)));
        let x = c.add(x, c.to_f32(self.patch_b));
        let mut x = c.add(x, c.to_f32(self.pos_embed));
        let hd = (hp.vis_hidden / hp.vis_heads) as i64;
        let heads = hp.vis_heads as i64;
        for b in &self.vis {
            let r = x;
            let h = c.layer_norm(x, b.ln1_w, b.ln1_b, hp.vis_eps);
            let split = |w, bias| c.cont(c.permute(c.reshape4(c.linear(h, w, Some(bias)), hd, heads, np, batch), 0, 2, 1, 3));
            let (q, k, v) = (split(b.q_w, b.q_b), split(b.k_w, b.k_b), split(b.v_w, b.v_b));
            let a = c.flash_attn(q, c.cast(k, F16), c.cast(v, F16), None, 1.0 / (hd as f32).sqrt());
            let a = c.reshape3(a, hp.vis_hidden as i64, np, batch);
            let h = c.add(c.linear(a, b.o_w, Some(b.o_b)), r);
            let r = h;
            let m = c.layer_norm(h, b.ln2_w, b.ln2_b, hp.vis_eps);
            let m = c.linear(c.gelu(c.linear(m, b.fc1_w, Some(b.fc1_b))), b.fc2_w, Some(b.fc2_b));
            x = c.add(m, r);
        }
        let x = c.layer_norm(x, self.post_ln_w, self.post_ln_b, hp.vis_eps);
        c.linear(x, self.head_w, Some(self.head_b))
    }

    /// Gemma-1 RMSNorm: (1 + scale) * rms_norm(x).
    fn gemma_norm(c: &Ctx, x: T, scale: T, eps: f32) -> T {
        let n = c.rms_norm(x, eps);
        c.add(n, c.mul(n, c.to_f32(scale)))
    }

    /// VLM prefill over the prefix [hidden, len]; returns the per-layer F16 K and V taps.
    fn prefill_graph(&self, c: &Ctx, x0: T, pos: T, len: i64) -> (T, Vec<T>, Vec<T>) {
        let hp = &self.hp;
        let (hd, nh, nkv) = (hp.head_dim as i64, hp.vlm_heads as i64, hp.kv_heads as i64);
        let (mut ks, mut vs) = (Vec::new(), Vec::new());
        let mut x = x0;
        for b in &self.vlm {
            let r = x;
            let h = Self::gemma_norm(c, x, b.attn_norm, hp.eps);
            let q = c.rope_neox(c.reshape3(c.linear(h, b.q, None), hd, nh, len), pos, hd as i32, hp.rope_base);
            let k = c.rope_neox(c.reshape3(c.linear(h, b.k, None), hd, nkv, len), pos, hd as i32, hp.rope_base);
            let v = c.reshape3(c.linear(h, b.v, None), hd, nkv, len);
            let q = c.cont(c.permute(q, 0, 2, 1, 3));
            let k16 = c.cast(c.cont(c.permute(k, 0, 2, 1, 3)), F16);
            let v16 = c.cast(c.cont(c.permute(v, 0, 2, 1, 3)), F16);
            set_output(k16);
            set_output(v16);
            ks.push(k16);
            vs.push(v16);
            let a = c.reshape2(c.flash_attn(q, k16, v16, None, 1.0 / (hd as f32).sqrt()), hp.vlm_hidden as i64, len);
            let h = c.add(c.linear(a, b.o, None), r);
            let r = h;
            let m = Self::gemma_norm(c, h, b.ffw_norm, hp.eps);
            let m = c.linear(c.geglu(c.linear(m, b.gate, None), c.linear(m, b.up, None)), b.down, None);
            x = c.add(m, r);
        }
        (Self::gemma_norm(c, x, self.vlm_final, hp.eps), ks, vs)
    }

    /// One ODE step of the expert: velocity [action_dim, horizon] and x + dt * v.
    #[allow(clippy::too_many_arguments)]
    fn ode_step_graph(&self, c: &Ctx, x_t: T, act_pos: T, kbufs: &[T], vbufs: &[T], mods_attn: &[T], mods_ffw: &[T], mod_final: T,
                      prefix_len: usize, dt: f32, writes: &mut Vec<T>) -> (T, T) {
        let hp = &self.hp;
        let (hd, nh, nkv, eh, na) = (hp.head_dim as i64, hp.exp_heads as i64, hp.kv_heads as i64, hp.exp_hidden as i64, hp.horizon as i64);
        let es4 = std::mem::size_of::<f32>();
        let split = |m: T| (c.view1(m, eh, 0), c.view1(m, eh, eh as usize * es4), c.view1(m, eh, 2 * eh as usize * es4));
        // `scale` columns already hold (1 + scale), folded in on the host.
        let ada = |x: T, s: T, sh: T| c.add(c.mul(c.rms_norm(x, hp.eps), s), sh);
        let mut x = c.linear(x_t, self.action_in_w, Some(self.action_in_b));
        for (l, b) in self.exp.iter().enumerate() {
            let (s, sh, gate) = split(mods_attn[l]);
            let h = ada(x, s, sh);
            let q = c.rope_neox(c.reshape3(c.linear(h, b.q, None), hd, nh, na), act_pos, hd as i32, hp.rope_base);
            let k = c.rope_neox(c.reshape3(c.linear(h, b.k, None), hd, nkv, na), act_pos, hd as i32, hp.rope_base);
            let v = c.reshape3(c.linear(h, b.v, None), hd, nkv, na);
            let q = c.cont(c.permute(q, 0, 2, 1, 3));
            let k = c.cont(c.permute(k, 0, 2, 1, 3));
            let v = c.cont(c.permute(v, 0, 2, 1, 3));
            // Write this step's action K/V into the tail of the joint cache, then attend over all of it.
            let (kb, vb) = (kbufs[l], vbufs[l]);
            let es = Ctx::element_size(kb);
            let joint = Ctx::ne(kb, 1) as usize;
            let tail = |buf: T| c.view3(buf, hd, na, nkv, hd as usize * es, joint * hd as usize * es, prefix_len * hd as usize * es);
            writes.push(c.cpy(k, tail(kb)));
            writes.push(c.cpy(v, tail(vb)));
            let a = c.reshape2(c.flash_attn(q, kb, vb, None, 1.0 / (hd as f32).sqrt()), nh * hd, na);
            let h = c.add(x, c.mul(c.linear(a, b.o, None), gate));
            let (s, sh, gate) = split(mods_ffw[l]);
            let m = ada(h, s, sh);
            let m = c.linear(c.geglu(c.linear(m, b.gate, None), c.linear(m, b.up, None)), b.down, None);
            x = c.add(h, c.mul(m, gate));
        }
        let (s, sh, _) = split(mod_final);
        let v_t = c.linear(ada(x, s, sh), self.action_out_w, Some(self.action_out_b));
        (v_t, c.add(x_t, c.scale(v_t, dt)))
    }

    /// Runs the model. Returns [horizon, action_dim] actions; fills `taps` when given.
    pub fn infer(&self, inp: &Input, mut taps: Option<&mut Taps>) -> Result<(Vec<f32>, Timing), String> {
        let hp = &self.hp;
        let t0 = Instant::now();
        let n_img = inp.images.len();
        let px = 3 * hp.image_size * hp.image_size;
        if n_img == 0 || n_img > hp.num_cameras { return Err(format!("need 1 to {} images, got {n_img}", hp.num_cameras)); }
        if inp.images.iter().any(|i| i.len() != px) { return Err(format!("each image must be 3x{0}x{0} floats", hp.image_size)); }
        if inp.tokens.len() != hp.max_tokens || inp.mask.len() != hp.max_tokens { return Err(format!("tokens and mask must be {} long", hp.max_tokens)); }
        if inp.noise.len() != hp.horizon * hp.action_dim { return Err("noise must be horizon x action_dim".into()); }
        if inp.tokens.iter().any(|&t| t < 0 || t as usize >= hp.vocab) { return Err("token id out of range".into()); }
        let n_lang = inp.mask.iter().take_while(|&&m| m).count();
        if inp.mask[n_lang..].iter().any(|&m| m) { return Err("the token mask must be one leading run".into()); }
        let prefix_len = n_img * hp.n_patches + n_lang;
        let per_img = hp.n_patches * hp.vlm_hidden;

        // Vision: all cameras in one batched pass.
        let mut prefix = vec![0f32; prefix_len * hp.vlm_hidden];
        {
            let mut sg = Staged::new(32 << 20, 8192);
            let pixels = sg.ctx.t4(F32, hp.image_size as i64, hp.image_size as i64, 3, n_img as i64);
            set_input(pixels);
            let out = self.vision_graph(&sg.ctx, pixels);
            set_output(out);
            sg.expand(out);
            sg.alloc(&self.be);
            for (i, img) in inp.images.iter().enumerate() { upload(pixels, img, i * px); }
            sg.compute(self.be.main());
            download(out, &mut prefix[..n_img * per_img], 0);
        }
        let t_vis = t0.elapsed();

        // Language embedding (valid tokens), scaled by sqrt(hidden).
        if n_lang > 0 {
            let mut sg = Staged::new(32 << 20, 1024);
            let tok = sg.ctx.t1(I32, n_lang as i64);
            set_input(tok);
            let emb = sg.ctx.scale(sg.ctx.get_rows(self.embed, tok), (hp.vlm_hidden as f32).sqrt());
            set_output(emb);
            sg.expand(emb);
            sg.alloc(&self.be);
            upload(tok, &inp.tokens[..n_lang], 0);
            sg.compute(self.be.main());
            download(emb, &mut prefix[n_img * per_img..], 0);
        }
        if let Some(t) = taps.as_deref_mut() {
            t.vision = (0..n_img).map(|i| prefix[i * per_img..(i + 1) * per_img].to_vec()).collect();
            t.lang = prefix[n_img * per_img..].to_vec();
        }

        // VLM prefill, keeping the F16 K/V of every layer.
        let tp = Instant::now();
        let kv_len = hp.head_dim * prefix_len * hp.kv_heads;
        let n_layers = self.vlm.len();
        let mut kcache = vec![0u16; n_layers * kv_len];
        let mut vcache = vec![0u16; n_layers * kv_len];
        {
            let mut sg = Staged::new(64 << 20, 65536);
            let x = sg.ctx.t2(F32, hp.vlm_hidden as i64, prefix_len as i64);
            let pos = sg.ctx.t1(I32, prefix_len as i64);
            set_input(x);
            set_input(pos);
            let (fin, ks, vs) = self.prefill_graph(&sg.ctx, x, pos, prefix_len as i64);
            sg.expand(fin);
            for k in &ks { sg.expand(*k); }
            for v in &vs { sg.expand(*v); }
            sg.alloc(&self.be);
            upload(x, &prefix, 0);
            upload(pos, &(0..prefix_len as i32).collect::<Vec<_>>(), 0);
            sg.compute(self.be.main());
            for l in 0..n_layers {
                download(ks[l], &mut kcache[l * kv_len..(l + 1) * kv_len], 0);
                download(vs[l], &mut vcache[l * kv_len..(l + 1) * kv_len], 0);
            }
        }
        if let Some(t) = taps.as_deref_mut() {
            let f = |c: &[u16]| (0..n_layers).map(|l| c[l * kv_len..(l + 1) * kv_len].iter().map(|&h| f16_to_f32(h)).collect()).collect();
            t.keys = f(&kcache);
            t.values = f(&vcache);
        }
        let t_pre = tp.elapsed();

        // Time conditioning for all steps at once: sincos -> MLP -> every adaRMSNorm projection.
        let to = Instant::now();
        let steps = hp.steps;
        let dt = -1.0 / steps as f32;
        let mod_dim = 3 * hp.exp_hidden;
        let per_site = mod_dim * steps;
        let mut mod_attn = vec![0f32; n_layers * per_site];
        let mut mod_ffw = vec![0f32; n_layers * per_site];
        let mut mod_fin = vec![0f32; per_site];
        {
            let mut sincos = vec![0f32; hp.cond_dim * steps];
            for s in 0..steps {
                time_sincos(1.0 + s as f32 * dt, hp.min_period, hp.max_period, &mut sincos[s * hp.cond_dim..(s + 1) * hp.cond_dim]);
            }
            let mut sg = Staged::new(64 << 20, 8192);
            let c = &sg.ctx;
            let st = c.t2(F32, hp.cond_dim as i64, steps as i64);
            set_input(st);
            let cond = c.silu(c.linear(c.silu(c.linear(st, self.time_in_w, Some(self.time_in_b))), self.time_out_w, Some(self.time_out_b)));
            let mut outs = Vec::new();
            for b in &self.exp {
                outs.push(c.linear(cond, b.attn_ada_w, Some(b.attn_ada_b)));
                outs.push(c.linear(cond, b.ffw_ada_w, Some(b.ffw_ada_b)));
            }
            outs.push(c.linear(cond, self.exp_final_ada_w, Some(self.exp_final_ada_b)));
            for o in &outs { set_output(*o); sg.expand(*o); }
            sg.alloc_simple(self.be.main());
            upload(st, &sincos, 0);
            sg.compute(self.be.main());
            for l in 0..n_layers {
                download(outs[2 * l], &mut mod_attn[l * per_site..(l + 1) * per_site], 0);
                download(outs[2 * l + 1], &mut mod_ffw[l * per_site..(l + 1) * per_site], 0);
            }
            download(outs[2 * n_layers], &mut mod_fin, 0);
            // Fold the adaRMSNorm "+1" into the scale third of every column.
            for buf in [&mut mod_attn, &mut mod_ffw, &mut mod_fin] {
                for col in buf.chunks_mut(mod_dim) { for v in &mut col[..hp.exp_hidden] { *v += 1.0; } }
            }
        }

        // Joint K/V cache per layer: the prefix part written once, the action tail rewritten each step.
        let joint = prefix_len + hp.horizon;
        let kv_ctx = Ctx::new(unsafe { sys::ggml_tensor_overhead() } * (2 * n_layers + 8));
        let kbufs: Vec<T> = (0..n_layers).map(|_| kv_ctx.t3(F16, hp.head_dim as i64, joint as i64, hp.kv_heads as i64)).collect();
        let vbufs: Vec<T> = (0..n_layers).map(|_| kv_ctx.t3(F16, hp.head_dim as i64, joint as i64, hp.kv_heads as i64)).collect();
        let kv_buf = unsafe { sys::ggml_backend_alloc_ctx_tensors(kv_ctx.0, self.be.main()) };
        assert!(!kv_buf.is_null(), "cannot allocate the K/V cache");
        for l in 0..n_layers {
            upload(kbufs[l], &kcache[l * kv_len..(l + 1) * kv_len], 0);
            upload(vbufs[l], &vcache[l * kv_len..(l + 1) * kv_len], 0);
        }

        let mut sg = Staged::new(96 << 20, 32768);
        let (x_t, act_pos, ma, mf, mfin);
        let (v_t, x_next);
        {
            let c = &sg.ctx;
            x_t = c.t2(F32, hp.action_dim as i64, hp.horizon as i64);
            act_pos = c.t1(I32, hp.horizon as i64);
            set_input(x_t);
            set_input(act_pos);
            ma = (0..n_layers).map(|_| { let t = c.t1(F32, mod_dim as i64); set_input(t); t }).collect::<Vec<_>>();
            mf = (0..n_layers).map(|_| { let t = c.t1(F32, mod_dim as i64); set_input(t); t }).collect::<Vec<_>>();
            mfin = c.t1(F32, mod_dim as i64);
            set_input(mfin);
            let mut writes = Vec::new();
            let r = self.ode_step_graph(c, x_t, act_pos, &kbufs, &vbufs, &ma, &mf, mfin, prefix_len, dt, &mut writes);
            v_t = r.0;
            x_next = r.1;
            set_output(v_t);
            set_output(x_next);
            // The K/V tail writes must run before the attention that reads them: expand them first.
            for w in &writes { sg.expand(*w); }
            sg.expand(x_next);
            sg.expand(v_t);
        }
        sg.alloc(&self.be);
        let act_positions: Vec<i32> = (0..hp.horizon as i32).map(|i| prefix_len as i32 + i).collect();
        upload(act_pos, &act_positions, 0);
        let mut x = inp.noise.to_vec();
        let mut next = vec![0f32; x.len()];
        for s in 0..steps {
            upload(x_t, &x, 0);
            for l in 0..n_layers {
                upload(ma[l], &mod_attn[l * per_site + s * mod_dim..l * per_site + (s + 1) * mod_dim], 0);
                upload(mf[l], &mod_ffw[l * per_site + s * mod_dim..l * per_site + (s + 1) * mod_dim], 0);
            }
            upload(mfin, &mod_fin[s * mod_dim..(s + 1) * mod_dim], 0);
            if self.be.gpu.is_none() { upload(act_pos, &act_positions, 0); }
            sg.compute(self.be.main());
            if s == 0 {
                if let Some(t) = taps.as_deref_mut() {
                    t.v_first = vec![0f32; x.len()];
                    download(v_t, &mut t.v_first, 0);
                }
            }
            download(x_next, &mut next, 0);
            std::mem::swap(&mut x, &mut next);
        }
        drop(sg);
        unsafe { sys::ggml_backend_buffer_free(kv_buf) };
        drop(kv_ctx);
        let t_ode = to.elapsed();
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
        Ok((x, Timing { vision_ms: ms(t_vis), prefill_ms: ms(t_pre), ode_ms: ms(t_ode), total_ms: ms(t0.elapsed()) }))
    }
}

/// openpi's sinusoidal time embedding, computed in f64 as the reference does.
pub fn time_sincos(t: f32, min_period: f32, max_period: f32, out: &mut [f32]) {
    let n = out.len() / 2;
    let (lmin, lmax) = ((min_period as f64).ln(), (max_period as f64).ln());
    for i in 0..n {
        let frac = if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 };
        let period = (lmin + frac * (lmax - lmin)).exp();
        let phase = 2.0 * std::f64::consts::PI / period * t as f64;
        out[i] = phase.sin() as f32;
        out[n + i] = phase.cos() as f32;
    }
}

pub fn f16_to_f32(h: u16) -> f32 { unsafe { sys::ggml_fp16_to_fp32(h) } }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sincos_matches_openpi_endpoints() {
        let mut o = vec![0f32; 1024];
        time_sincos(1.0, 4e-3, 4.0, &mut o);
        // Last frequency has period 4: sin(2*pi/4) = 1, cos = 0.
        assert!((o[511] - 1.0).abs() < 1e-6 && o[1023].abs() < 1e-6);
        // First frequency has period 4e-3: phase 2*pi*250 -> sin 0, cos 1.
        assert!(o[0].abs() < 1e-4 && (o[512] - 1.0).abs() < 1e-6);
    }
}
