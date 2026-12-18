# SPDX-License-Identifier: Apache-2.0
# Port of pi0 (Physical Intelligence's openpi, as packaged by LeRobot 0.6.1: lerobot/policies/pi0,
# lerobot/policies/pi_gemma.py; Apache-2.0) to MLX. Checkpoint: lerobot/pi0_base (PaliGemma 3B with a
# Gemma 300M action expert; weights under the Gemma terms of use).
"""pi0 on MLX: PaliGemma (SigLIP So400m/14 + Gemma 2B) reads the images and the task once (prefix,
cached keys and values per layer), then a Gemma 300M action expert denoises a 50-action chunk in 10
Euler steps of flow matching, attending to the prefix cache.

  prefix  = [image tokens (256 per camera), task tokens (48, padded)]   -> Gemma 2B layers
  suffix  = [state token, 50 action tokens (noisy action + time)]        -> Gemma 300M layers
  each layer: one attention over prefix + suffix, each token with its own expert's projections.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# SigLIP So400m/14 at 224 px
V_DIM, V_LAYERS, V_HEADS, V_MLP, PATCH, IMG = 1152, 27, 16, 4304, 14, 224
N_PATCH = (IMG // PATCH) ** 2  # 256 tokens per camera
# Gemma 2B (prefix) and Gemma 300M (action expert): 18 layers each, 8 query heads, 1 key/value head
P_DIM, P_MLP, E_DIM, E_MLP = 2048, 16384, 1024, 4096
LAYERS, HEADS, HEAD_DIM = 18, 8, 256
CHUNK, MAX_DIM, STEPS, TOKENS = 50, 32, 10, 48
EPS, THETA = 1e-6, 10000.0
MASK_VALUE = -2.3819763e38  # openpi's additive mask value (scores are float32)
FAST = True  # fused MLX attention / rms_norm; False = step-by-step float32 reference path
TRIM_TEXT = True  # drop the masked padding after the task tokens (same result, shorter prefix)


def gelu_tanh(x):
    return 0.5 * x * (1.0 + mx.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


class RMSNorm(nn.Module):
    """Gemma RMSNorm: x / rms(x) * (1 + w). FAST uses MLX's fused kernel with (1 + w) folded at
    load (float32 accumulation inside); the reference path computes it step by step in float32."""

    def __init__(self, d):
        super().__init__()
        self.weight = mx.zeros((d,))

    def __call__(self, x):
        if FAST:
            return mx.fast.rms_norm(x, self.weight.astype(x.dtype), EPS)  # weight holds (1 + w) after Pi0.load
        xf = x.astype(mx.float32)
        y = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + EPS)
        return (y * self.weight.astype(mx.float32)).astype(x.dtype)


def rope_table(pos: mx.array):
    """HF Gemma rotary: inv_freq over half the head, cos/sin repeated for both halves. pos: [B, L]."""
    inv = 1.0 / (THETA ** (mx.arange(0, HEAD_DIM, 2, dtype=mx.float32) / HEAD_DIM))
    f = pos.astype(mx.float32)[..., None] * inv  # [B, L, 128]
    emb = mx.concatenate([f, f], axis=-1)
    return mx.cos(emb)[:, None], mx.sin(emb)[:, None]  # [B, 1, L, 256]


def rope(x, table):
    cos, sin = table
    h = HEAD_DIM // 2
    x1, x2 = x[..., :h], x[..., h:]
    rot = mx.concatenate([-x2, x1], axis=-1)
    if FAST:
        return x * cos.astype(x.dtype) + rot * sin.astype(x.dtype)
    return (x.astype(mx.float32) * cos + rot.astype(mx.float32) * sin).astype(x.dtype)


def attend(q, k, v, mask):
    """q [B,8,Lq,256], k/v [B,1,Lk,256], mask bool [B,Lq,Lk] -> [B,Lq,8*256]. Scores in float32."""
    if FAST:
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=HEAD_DIM ** -0.5, mask=mask[:, None])
        B, H, L, D = o.shape
        return o.transpose(0, 2, 1, 3).reshape(B, L, H * D)
    s = (q.astype(mx.float32) @ k.astype(mx.float32).transpose(0, 1, 3, 2)) * (HEAD_DIM ** -0.5)
    s = mx.where(mask[:, None], s, MASK_VALUE)
    p = mx.softmax(s, axis=-1).astype(v.dtype)
    o = p @ v  # broadcast over the 8 heads (one key/value head)
    B, H, L, D = o.shape
    return o.transpose(0, 2, 1, 3).reshape(B, L, H * D)


# ---------------------------------------------------------------- vision (SigLIP)
class VisionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(V_DIM, eps=EPS)
        self.layer_norm2 = nn.LayerNorm(V_DIM, eps=EPS)
        self.q_proj = nn.Linear(V_DIM, V_DIM)
        self.k_proj = nn.Linear(V_DIM, V_DIM)
        self.v_proj = nn.Linear(V_DIM, V_DIM)
        self.out_proj = nn.Linear(V_DIM, V_DIM)
        self.fc1 = nn.Linear(V_DIM, V_MLP)
        self.fc2 = nn.Linear(V_MLP, V_DIM)

    def __call__(self, x):
        B, L, _ = x.shape
        h = self.layer_norm1(x)
        sh = lambda t: t.reshape(B, L, V_HEADS, V_DIM // V_HEADS).transpose(0, 2, 1, 3)  # noqa: E731
        q, k, v = sh(self.q_proj(h)), sh(self.k_proj(h)), sh(self.v_proj(h))
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=(V_DIM // V_HEADS) ** -0.5)
        x = x + self.out_proj(o.transpose(0, 2, 1, 3).reshape(B, L, V_DIM))
        return x + self.fc2(gelu_tanh(self.fc1(self.layer_norm2(x))))


class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_w = mx.zeros((PATCH * PATCH * 3, V_DIM))  # conv 14x14/14 as a matmul over (kh, kw, c)
        self.patch_b = mx.zeros((V_DIM,))
        self.pos = mx.zeros((N_PATCH, V_DIM))
        self.layers = [VisionLayer() for _ in range(V_LAYERS)]
        self.post_layernorm = nn.LayerNorm(V_DIM, eps=EPS)
        self.proj = nn.Linear(V_DIM, P_DIM)  # multi_modal_projector

    def __call__(self, nhwc):
        """nhwc: [B, 224, 224, 3] in [-1, 1] -> [B, 256, 2048]."""
        B = nhwc.shape[0]
        g = IMG // PATCH
        p = nhwc.reshape(B, g, PATCH, g, PATCH, 3).transpose(0, 1, 3, 2, 4, 5).reshape(B, g * g, PATCH * PATCH * 3)
        x = p.astype(self.patch_w.dtype) @ self.patch_w + self.patch_b + self.pos
        for layer in self.layers:
            x = layer(x)
        return self.proj(self.post_layernorm(x))


# ---------------------------------------------------------------- Gemma layers (prefix and expert)
class GemmaLayer(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.input_layernorm = RMSNorm(d)
        self.post_attention_layernorm = RMSNorm(d)
        self.q_proj = nn.Linear(d, HEADS * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(d, HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(d, HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(HEADS * HEAD_DIM, d, bias=False)
        self.gate_proj = nn.Linear(d, ff, bias=False)
        self.up_proj = nn.Linear(d, ff, bias=False)
        self.down_proj = nn.Linear(ff, d, bias=False)

    def qkv(self, x, table):
        B, L, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).reshape(B, L, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(B, L, 1, HEAD_DIM).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(B, L, 1, HEAD_DIM).transpose(0, 2, 1, 3)
        return rope(q, table), rope(k, table), v

    def finish(self, x, att):
        x = x + self.o_proj(att)
        h = self.post_attention_layernorm(x)
        return x + self.down_proj(gelu_tanh(self.gate_proj(h)) * self.up_proj(h))


class Stack(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.layers = [GemmaLayer(d, ff) for _ in range(LAYERS)]
        self.norm = RMSNorm(d)


def att_2d(pad: mx.array, ar: mx.array) -> mx.array:
    """big_vision's make_att_2d_masks: pad bool [B, N], ar int [B, N] -> bool [B, N, N]."""
    c = mx.cumsum(ar, axis=1)
    return (c[:, None, :] <= c[:, :, None]) & pad[:, None, :] & pad[:, :, None]


def time_embedding(t: float, dim: int = E_DIM, lo: float = 0.004, hi: float = 4.0) -> np.ndarray:
    """openpi's sine-cosine embedding of the flow time (float64, as LeRobot computes it on CPU)."""
    frac = np.linspace(0.0, 1.0, dim // 2, dtype=np.float64)
    period = lo * (hi / lo) ** frac
    x = (1.0 / period * 2 * math.pi) * t
    return np.concatenate([np.sin(x), np.cos(x)]).astype(np.float32)


class Pi0(nn.Module):
    def __init__(self, dtype=mx.float16):
        super().__init__()
        self.vision = Vision()
        self.embed = mx.zeros((257152, P_DIM))  # tied with paligemma.lm_head
        self.prefix = Stack(P_DIM, P_MLP)
        self.expert = Stack(E_DIM, E_MLP)
        self.state_proj = nn.Linear(MAX_DIM, E_DIM)
        self.action_in_proj = nn.Linear(MAX_DIM, E_DIM)
        self.action_out_proj = nn.Linear(E_DIM, MAX_DIM)
        self.action_time_mlp_in = nn.Linear(2 * E_DIM, E_DIM)
        self.action_time_mlp_out = nn.Linear(E_DIM, E_DIM)
        self.dtype = dtype
        self.cfg: dict = {}
        self.image_keys: list[str] = []
        self.state_dim = MAX_DIM
        self.action_dim = MAX_DIM
        self.chunk = CHUNK

    # ---------------------------------------------------------- loading
    @classmethod
    def load(cls, checkpoint: str | Path, dtype: str = "float16", tokenizer_dir: str | Path | None = None) -> "Pi0":
        ck = Path(checkpoint)
        dt = {"float16": mx.float16, "bfloat16": mx.bfloat16, "float32": mx.float32}[dtype]
        m = cls(dt)
        m.cfg = json.loads((ck / "config.json").read_text())
        if m.cfg.get("type") != "pi0":
            raise ValueError(f"{ck} is a {m.cfg.get('type')!r} checkpoint, not pi0")
        m.image_keys = [k for k, f in m.cfg["input_features"].items() if f["type"] == "VISUAL"]
        m.state_dim = int(m.cfg["input_features"]["observation.state"]["shape"][0])
        m.action_dim = int(m.cfg["output_features"]["action"]["shape"][0])
        w = mx.load(str(ck / "model.safetensors"))
        pw = "paligemma_with_expert."
        vm = pw + "paligemma.model.vision_tower.vision_model."
        out = {}

        def put(dst, src, t=None):
            a = w[src]
            out[dst] = a if t is None else t(a)

        conv = w[vm + "embeddings.patch_embedding.weight"]  # [O, C, kh, kw]
        out["vision.patch_w"] = conv.transpose(2, 3, 1, 0).reshape(PATCH * PATCH * 3, V_DIM)
        put("vision.patch_b", vm + "embeddings.patch_embedding.bias")
        put("vision.pos", vm + "embeddings.position_embedding.weight")
        for i in range(V_LAYERS):
            s = f"{vm}encoder.layers.{i}."
            for a, b in (("layer_norm1", "layer_norm1"), ("layer_norm2", "layer_norm2"), ("q_proj", "self_attn.q_proj"),
                         ("k_proj", "self_attn.k_proj"), ("v_proj", "self_attn.v_proj"), ("out_proj", "self_attn.out_proj"),
                         ("fc1", "mlp.fc1"), ("fc2", "mlp.fc2")):
                put(f"vision.layers.{i}.{a}.weight", s + b + ".weight")
                put(f"vision.layers.{i}.{a}.bias", s + b + ".bias")
        put("vision.post_layernorm.weight", vm + "post_layernorm.weight")
        put("vision.post_layernorm.bias", vm + "post_layernorm.bias")
        put("vision.proj.weight", pw + "paligemma.model.multi_modal_projector.linear.weight")
        put("vision.proj.bias", pw + "paligemma.model.multi_modal_projector.linear.bias")
        put("embed", pw + "paligemma.lm_head.weight")
        for name, src in (("prefix", pw + "paligemma.model.language_model."), ("expert", pw + "gemma_expert.model.")):
            for i in range(LAYERS):
                s = f"{src}layers.{i}."
                for a, b in (("input_layernorm", "input_layernorm"), ("post_attention_layernorm", "post_attention_layernorm"),
                             ("q_proj", "self_attn.q_proj"), ("k_proj", "self_attn.k_proj"), ("v_proj", "self_attn.v_proj"),
                             ("o_proj", "self_attn.o_proj"), ("gate_proj", "mlp.gate_proj"), ("up_proj", "mlp.up_proj"),
                             ("down_proj", "mlp.down_proj")):
                    put(f"{name}.layers.{i}.{a}.weight", s + b + ".weight")
            put(f"{name}.norm.weight", src + "norm.weight")
        for n in ("state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out"):
            put(f"{n}.weight", n + ".weight")
            put(f"{n}.bias", n + ".bias")
        for k in list(out):  # Gemma RMSNorm scales by (1 + w): store 1 + w once
            if k.startswith(("prefix.", "expert.")) and k.endswith(("layernorm.weight", "norm.weight")):
                out[k] = 1.0 + out[k]
        keep32 = ("layernorm", "layer_norm", "norm.weight")  # norms stay float32, as LeRobot keeps them
        cast = {k: (v if any(s in k for s in keep32) else v.astype(dt)) for k, v in out.items()}
        m.load_weights(list(cast.items()))
        mx.eval(m.parameters())
        del w
        m._load_processors(ck, tokenizer_dir)
        return m

    def _load_processors(self, ck: Path, tokenizer_dir):
        """PaliGemma tokenizer (gated by Google on Hugging Face: accept the licence, `hf auth login`)
        and the checkpoint's state/action statistics (lerobot/pi0_base has none: identity)."""
        import os

        from tokenizers import Tokenizer

        cands = [Path(tokenizer_dir)] if tokenizer_dir else []
        if os.environ.get("GEAS_PALIGEMMA_TOKENIZER"):
            cands.append(Path(os.environ["GEAS_PALIGEMMA_TOKENIZER"]))
        cands += [ck.parent / "paligemma-tokenizer", ck / "tokenizer"]
        tdir = next((c for c in cands if (c / "tokenizer.json").is_file()), None)
        if tdir is None:
            try:
                from huggingface_hub import snapshot_download

                tdir = Path(snapshot_download("google/paligemma-3b-pt-224",
                                              allow_patterns=["tokenizer.json", "tokenizer_config.json"]))
            except Exception as e:  # noqa: BLE001
                raise RuntimeError("pi0 needs the PaliGemma tokenizer: accept Google's licence at "
                                   "https://huggingface.co/google/paligemma-3b-pt-224, run `hf auth login`, "
                                   f"or put tokenizer.json in {ck.parent / 'paligemma-tokenizer'} ({e})") from e
        tk = Tokenizer.from_file(str(tdir / "tokenizer.json"))
        self.tokenizer = tk.compile() if hasattr(tk, "compile") else tk
        self.pad_id = 0  # <pad>

        def stats(pattern, key, dim):
            for f in sorted(ck.glob(pattern)):
                d = mx.load(str(f))
                if f"{key}.mean" in d:
                    return np.asarray(d[f"{key}.mean"], np.float32), np.asarray(d[f"{key}.std"], np.float32), True
            return np.zeros(dim, np.float32), np.ones(dim, np.float32), False

        self.state_mean, self.state_std, sn = stats("policy_preprocessor*normalizer*.safetensors", "observation.state", self.state_dim)
        self.action_mean, self.action_std, an = stats("policy_postprocessor*unnormalizer*.safetensors", "action", self.action_dim)
        self.normalization = {"state": "mean_std" if sn else "identity", "action": "mean_std" if an else "identity"}

    # ---------------------------------------------------------- serving interface (as SmolVLA)
    def predict_chunk(self, obs: dict, noise=None, seed: int | None = None):
        """obs: model camera keys -> image (HWC/CHW, uint8 or [0,1]), observation.state (robot joints),
        task. Returns (normalized [50, d], robot units [50, d]), d = the robot's joint count for the
        32-dim base checkpoint, else the checkpoint's action size."""
        from geas_vla.smolvla import to_chw01

        keys = [k for k in self.image_keys if k in obs]
        if not keys:
            raise ValueError(f"no camera image; expected some of {self.image_keys}")
        images = [mx.array((resize_pad(to_chw01(obs[k]).transpose(1, 2, 0)) * 2.0 - 1.0)[None].astype(np.float32))
                  for k in keys]
        task = str(obs.get("task") or "")
        task = task if task.endswith("\n") else task + "\n"
        ids = self.tokenizer.encode(task, add_special_tokens=True).ids[:TOKENS]
        # Padded text tokens are masked out and sit after the real ones, so dropping them gives the
        # same actions. Rounded up to 8 so a new task rarely means recompiling the GPU kernels.
        width = min(TOKENS, max(8, -(-len(ids) // 8) * 8)) if TRIM_TEXT else TOKENS
        tok = np.full((1, width), self.pad_id, np.int32)
        tok[0, :len(ids)] = ids
        tmask = np.zeros((1, width), bool)
        tmask[0, :len(ids)] = True
        st = np.asarray(obs["observation.state"], np.float32).reshape(-1)
        n = st.shape[0]
        st = (st - self.state_mean[:n]) / (self.state_std[:n] + 1e-8)
        st32 = np.zeros((1, MAX_DIM), np.float32)
        st32[0, :n] = st
        if noise is None:
            key = mx.random.key(seed) if seed is not None else None
            noise = mx.random.normal((1, CHUNK, MAX_DIM), key=key)
        x = self.sample(images, [True] * len(images), mx.array(tok), mx.array(tmask), mx.array(st32), mx.array(noise))
        mx.eval(x)
        d = n if self.action_dim == MAX_DIM else self.action_dim
        norm = np.asarray(x[0, :, :d])
        return norm, norm * self.action_std[:d] + self.action_mean[:d]

    # ---------------------------------------------------------- model
    def embed_prefix(self, images: list[mx.array], img_masks: list[bool], tokens: mx.array, tok_mask: mx.array):
        """images: [B,224,224,3] in [-1,1]; tokens int [B,48]; tok_mask bool [B,48]."""
        B = tokens.shape[0]
        embs, pads = [], []
        if FAST and not hasattr(self, "_vision_c"):
            self._vision_c = mx.compile(self.vision)
        for img, ok in zip(images, img_masks):
            if not ok and FAST:
                continue  # a missing camera: its tokens would be masked out and not advance positions
            embs.append((self._vision_c if FAST else self.vision)(img.astype(self.dtype)))
            pads.append(mx.full((B, N_PATCH), ok))
        # Text embeddings scaled by sqrt(width), images not (openpi's Gemma `embed`).
        embs.append((self.embed[tokens].astype(mx.float32) * math.sqrt(P_DIM)).astype(self.dtype))
        pads.append(tok_mask)
        return mx.concatenate(embs, axis=1), mx.concatenate(pads, axis=1)

    def prefill(self, x, pad):
        """Run the prefix through Gemma 2B; returns per-layer (k, v) after rotary."""
        if FAST:
            if not hasattr(self, "_prefill_c"):
                self._prefill_c = mx.compile(lambda x, pad: [t for kv in self._prefill(x, pad) for t in kv])
            flat = self._prefill_c(x, pad)
            return [(flat[2 * i], flat[2 * i + 1]) for i in range(LAYERS)]
        return self._prefill(x, pad)

    def _prefill(self, x, pad):
        pos = mx.cumsum(pad.astype(mx.int32), axis=1) - 1
        table = rope_table(pos)
        mask = att_2d(pad, mx.zeros(pad.shape, mx.int32))
        cache = []
        for layer in self.prefix.layers:
            q, k, v = layer.qkv(x, table)
            cache.append((k, v))
            x = layer.finish(x, attend(q, k, v, mask))
        return cache

    def velocity(self, cache, pad, state, x_t, t: float):
        """One denoising step: v_t for x_t [B, 50, 32] at flow time t."""
        te = mx.array(time_embedding(t))
        if FAST:
            if not hasattr(self, "_velocity_c"):
                self._velocity_c = mx.compile(
                    lambda pad, state, x_t, te, *flat: self._velocity(
                        [(flat[2 * i], flat[2 * i + 1]) for i in range(LAYERS)], pad, state, x_t, te))
            return self._velocity_c(pad, state, x_t, te, *[t_ for kv in cache for t_ in kv])
        return self._velocity(cache, pad, state, x_t, te)

    def _velocity(self, cache, pad, state, x_t, te):
        B = x_t.shape[0]
        s = self.state_proj(state.astype(self.dtype))[:, None]
        a = self.action_in_proj(x_t.astype(self.dtype))
        te = mx.broadcast_to(te.astype(self.dtype), a.shape)
        at = self.action_time_mlp_out(nn.silu(self.action_time_mlp_in(mx.concatenate([a, te], axis=-1))))
        x = mx.concatenate([s, at], axis=1)  # [B, 51, 1024]
        n = x.shape[1]
        start = mx.sum(pad.astype(mx.int32), axis=1, keepdims=True)
        table = rope_table(start + mx.arange(n)[None])
        ar = mx.array([[1, 1] + [0] * (CHUNK - 1)] * B, dtype=mx.int32)
        suff = att_2d(mx.ones((B, n), dtype=mx.bool_), ar)
        mask = mx.concatenate([mx.broadcast_to(pad[:, None, :], (B, n, pad.shape[1])), suff], axis=2)
        for layer, (pk, pv) in zip(self.expert.layers, cache):
            q, k, v = layer.qkv(x, table)
            att = attend(q, mx.concatenate([pk, k], axis=2), mx.concatenate([pv, v], axis=2), mask)
            x = layer.finish(x, att)
        x = self.expert.norm(x)[:, -CHUNK:]
        return self.action_out_proj(x).astype(mx.float32)

    def sample(self, images, img_masks, tokens, tok_mask, state, noise, steps: int = STEPS):
        x, pad = self.embed_prefix(images, img_masks, tokens, tok_mask)
        cache = self.prefill(x, pad)
        dt = -1.0 / steps
        x_t = noise
        for i in range(steps):
            x_t = x_t + dt * self.velocity(cache, pad, state, x_t, 1.0 + i * dt)
        return x_t


def resize_pad(img: np.ndarray, size: int = IMG) -> np.ndarray:
    """HWC float [0,1] -> size x size, keeping the aspect ratio, centred black padding (openpi)."""
    h, w = img.shape[:2]
    r = max(h, w) / size
    nh, nw = int(h / r), int(w / r)
    ys = np.clip((np.arange(nh) + 0.5) * h / nh - 0.5, 0, h - 1)
    xs = np.clip((np.arange(nw) + 0.5) * w / nw - 0.5, 0, w - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
    top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    out_img = top * (1 - wy) + bot * wy
    out = np.zeros((size, size, img.shape[2]), np.float32)
    py, px = (size - nh) // 2, (size - nw) // 2
    out[py:py + nh, px:px + nw] = out_img
    return out
