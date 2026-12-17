# SPDX-License-Identifier: Apache-2.0
"""SmolVLA inference on MLX for Geas (written for MLX 0.32.5).

Model: LeRobot's SmolVLA (Apache-2.0, The HuggingFace Inc. team): the first 16 layers of
SmolVLM2-500M (SigLIP vision tower, scale-4 pixel-shuffle connector, SmolLM2 decoder) build a
prefix of image, language and state tokens; a 720-wide action expert of 16 layers (even layers
attend jointly over the cached prefix and the action tokens, odd layers cross-attend to the
prefix keys and values) predicts a flow-matching velocity, integrated with 10 Euler steps from
noise at t=1 to an action chunk at t=0.

Our own implementation. Behaviour checked against LeRobot's modeling_smolvla.py and
smolvlm_with_expert.py semantics as documented by mlx-smolvla 0.1.2 (Apache-2.0,
daniiarabdiev), which python/geas_vla/compare.py uses as the reference. Differences from it:
fused MLX kernels (scaled_dot_product_attention with grouped-query attention, RMSNorm),
cross-attention keys and values projected once per chunk instead of once per Euler step, the
denoising step compiled with mx.compile, and an optional bf16 compute path.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# SmolVLM2-500M vision tower and decoder, SmolVLA action expert.
V_DIM, V_LAYERS, V_HEADS, IMG, PATCH = 768, 12, 12, 512, 16
T_DIM, T_LAYERS, T_HEADS, KV_HEADS, HEAD, T_FF = 960, 16, 15, 5, 64, 2560
E_DIM, E_FF = 720, 2048
SHUFFLE = 4
ROPE_BASE = 10_000.0
EPS = 1e-5


# ---------------------------------------------------------------- RoPE (split-half, positions given)
def rope_table(positions: mx.array) -> tuple[mx.array, mx.array]:
    """cos, sin for [batch, seq] integer positions, shaped [batch, 1, seq, HEAD/2]."""
    half = HEAD // 2
    inv = mx.power(mx.array(ROPE_BASE, mx.float32), -(2.0 / HEAD) * mx.arange(half, dtype=mx.float32))
    ang = positions.astype(mx.float32)[..., None] * inv
    return mx.cos(ang)[:, None], mx.sin(ang)[:, None]


def rope(x: mx.array, table: tuple[mx.array, mx.array]) -> mx.array:
    """x: [batch, heads, seq, HEAD]."""
    c, s = table
    a, b = x[..., : HEAD // 2], x[..., HEAD // 2 :]
    c, s = c.astype(x.dtype), s.astype(x.dtype)
    return mx.concatenate([a * c - b * s, b * c + a * s], axis=-1)


def heads(x: mx.array, n: int) -> mx.array:
    b, s, _ = x.shape
    return x.reshape(b, s, n, HEAD).transpose(0, 2, 1, 3)


def merge(x: mx.array) -> mx.array:
    b, h, s, d = x.shape
    return x.transpose(0, 2, 1, 3).reshape(b, s, h * d)


def additive(mask: mx.array, dtype) -> mx.array:
    """Boolean [batch, q, k] (True = may attend) -> additive [batch, 1, q, k]."""
    return mx.where(mask[:, None], mx.array(0.0, dtype), mx.array(-1e9, dtype))


# ---------------------------------------------------------------- vision tower (SigLIP, 512 px)
class VisionAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(V_DIM, V_DIM)
        self.k_proj = nn.Linear(V_DIM, V_DIM)
        self.v_proj = nn.Linear(V_DIM, V_DIM)
        self.out_proj = nn.Linear(V_DIM, V_DIM)

    def __call__(self, x):
        b, s, _ = x.shape
        sh = lambda t: t.reshape(b, s, V_HEADS, -1).transpose(0, 2, 1, 3)
        o = mx.fast.scaled_dot_product_attention(sh(self.q_proj(x)), sh(self.k_proj(x)), sh(self.v_proj(x)),
                                                 scale=(V_DIM // V_HEADS) ** -0.5)
        return self.out_proj(o.transpose(0, 2, 1, 3).reshape(b, s, V_DIM))


class VisionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(V_DIM, 3072)
        self.fc2 = nn.Linear(3072, V_DIM)

    def __call__(self, x):
        return self.fc2(nn.gelu_approx(self.fc1(x)))  # tanh GELU, as gelu_pytorch_tanh


class VisionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(V_DIM, eps=1e-6)
        self.self_attn = VisionAttention()
        self.layer_norm2 = nn.LayerNorm(V_DIM, eps=1e-6)
        self.mlp = VisionMLP()

    def __call__(self, x):
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class VisionEmbeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Conv2d(3, V_DIM, kernel_size=PATCH, stride=PATCH)
        self.position_embedding = nn.Embedding((IMG // PATCH) ** 2, V_DIM)

    def __call__(self, nhwc):
        p = self.patch_embedding(nhwc)
        p = p.reshape(p.shape[0], -1, V_DIM)
        return p + self.position_embedding.weight[None, : p.shape[1]]


class Stack(nn.Module):
    """Holds `layers` so parameter names match the checkpoint (encoder.layers.N...)."""

    def __init__(self, layers):
        super().__init__()
        self.layers = layers


class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = VisionEmbeddings()
        self.encoder = Stack([VisionLayer() for _ in range(V_LAYERS)])
        self.post_layernorm = nn.LayerNorm(V_DIM, eps=1e-6)

    def __call__(self, pixels_nchw):
        x = self.embeddings(pixels_nchw.transpose(0, 2, 3, 1))
        for layer in self.encoder.layers:
            x = layer(x)
        return self.post_layernorm(x)


class ModalityProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(V_DIM * SHUFFLE**2, T_DIM, bias=False)


class Connector(nn.Module):
    """Idefics3 pixel shuffle (32x32 patches -> 8x8 tokens of 16 x 768) and a projection to 960."""

    def __init__(self):
        super().__init__()
        self.modality_projection = ModalityProjection()

    def __call__(self, x):
        b, s, d = x.shape
        side, r = int(math.isqrt(s)), SHUFFLE
        x = x.reshape(b, side, side // r, d * r).transpose(0, 2, 1, 3)
        x = x.reshape(b, side // r, side // r, d * r * r).transpose(0, 2, 1, 3)
        return self.modality_projection.proj(x.reshape(b, s // (r * r), d * r * r))


# ---------------------------------------------------------------- decoder (SmolLM2, first 16 layers)
class SwiGLU(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.gate_proj = nn.Linear(d, ff, bias=False)
        self.up_proj = nn.Linear(d, ff, bias=False)
        self.down_proj = nn.Linear(ff, d, bias=False)

    def fuse(self):
        """One [d, 2 ff] matmul for gate and up (fewer GPU kernels per layer; same arithmetic)."""
        object.__setattr__(self, "_gu", mx.concatenate([self.gate_proj.weight, self.up_proj.weight], 0).T)

    def __call__(self, x):
        gu = self.__dict__.get("_gu")
        if gu is not None:
            h = x @ gu
            ff = h.shape[-1] // 2
            return self.down_proj(nn.silu(h[..., :ff]) * h[..., ff:])
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


def fuse_qkv(attn):
    object.__setattr__(attn, "_qkv", mx.concatenate([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], 0).T)


def qkv(attn, x):
    """q, k, v projections of x: one matmul when fused."""
    w = attn.__dict__.get("_qkv")
    if w is None:
        return attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)
    y = x @ w
    nq, nk = T_HEADS * HEAD, KV_HEADS * HEAD
    return y[..., :nq], y[..., nq : nq + nk], y[..., nq + nk :]


class TextAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(T_DIM, T_HEADS * HEAD, bias=False)
        self.k_proj = nn.Linear(T_DIM, KV_HEADS * HEAD, bias=False)
        self.v_proj = nn.Linear(T_DIM, KV_HEADS * HEAD, bias=False)
        self.o_proj = nn.Linear(T_HEADS * HEAD, T_DIM, bias=False)

    def __call__(self, x, table, mask):
        q, k, v = qkv(self, x)
        q = rope(heads(q, T_HEADS), table)
        k = rope(heads(k, KV_HEADS), table)
        v = heads(v, KV_HEADS)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=HEAD**-0.5, mask=mask)
        return self.o_proj(merge(o)), k, v


class TextLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(T_DIM, eps=EPS)
        self.self_attn = TextAttention()
        self.post_attention_layernorm = nn.RMSNorm(T_DIM, eps=EPS)
        self.mlp = SwiGLU(T_DIM, T_FF)

    def __call__(self, x, table, mask):
        a, k, v = self.self_attn(self.input_layernorm(x), table, mask)
        x = x + a
        return x + self.mlp(self.post_attention_layernorm(x)), k, v


class Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(49280, T_DIM)
        self.layers = [TextLayer() for _ in range(T_LAYERS)]
        self.norm = nn.RMSNorm(T_DIM, eps=EPS)


# ---------------------------------------------------------------- action expert
class ExpertAttention(nn.Module):
    def __init__(self, kv_in):
        super().__init__()
        self.q_proj = nn.Linear(E_DIM, T_HEADS * HEAD, bias=False)
        self.k_proj = nn.Linear(kv_in, KV_HEADS * HEAD, bias=False)
        self.v_proj = nn.Linear(kv_in, KV_HEADS * HEAD, bias=False)
        self.o_proj = nn.Linear(T_HEADS * HEAD, E_DIM, bias=False)


class ExpertLayer(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.joint = i % 2 == 0  # even: attend over [prefix ; actions]; odd: cross-attend to the prefix
        self.input_layernorm = nn.RMSNorm(E_DIM, eps=EPS)
        self.self_attn = ExpertAttention(E_DIM if self.joint else KV_HEADS * HEAD)
        self.post_attention_layernorm = nn.RMSNorm(E_DIM, eps=EPS)
        self.mlp = SwiGLU(E_DIM, E_FF)


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [ExpertLayer(i) for i in range(T_LAYERS)]
        self.norm = nn.RMSNorm(E_DIM, eps=EPS)


def time_embedding(t: mx.array, dim: int = E_DIM, lo: float = 0.004, hi: float = 4.0) -> mx.array:
    frac = mx.linspace(0.0, 1.0, dim // 2, dtype=mx.float32)
    period = lo * mx.power(mx.array(hi / lo, mx.float32), frac)
    ang = t.astype(mx.float32)[:, None] * (2.0 * math.pi / period)[None]
    return mx.concatenate([mx.sin(ang), mx.cos(ang)], axis=1)


# ---------------------------------------------------------------- preprocessing
def resize_pad(chw: np.ndarray, size: int = IMG) -> np.ndarray:
    """Aspect-preserving bilinear resize (torch interpolate, align_corners=False), then zero padding
    on the left and top, as SmolVLA's resize_with_pad."""
    c, h, w = chw.shape
    if (h, w) == (size, size):
        return chw
    ratio = max(w / size, h / size)
    rh, rw = int(h / ratio), int(w / ratio)

    def coords(n_out, n_in):
        x = (np.arange(n_out, dtype=np.float32) + 0.5) * (np.float32(n_in) / np.float32(n_out)) - 0.5
        x0 = np.floor(x).astype(np.int64)
        return np.clip(x0, 0, n_in - 1), np.clip(x0 + 1, 0, n_in - 1), (x - x0).astype(np.float32)

    y0, y1, wy = coords(rh, h)
    x0, x1, wx = coords(rw, w)
    rows = chw[:, y0, :] * (1 - wy)[None, :, None] + chw[:, y1, :] * wy[None, :, None]
    out = rows[:, :, x0] * (1 - wx)[None, None, :] + rows[:, :, x1] * wx[None, None, :]
    padded = np.zeros((c, size, size), np.float32)
    padded[:, size - rh :, size - rw :] = out
    return padded


def _bilinear_index(n_out: int, n_in: int):
    x = (np.arange(n_out, dtype=np.float32) + 0.5) * (np.float32(n_in) / np.float32(n_out)) - 0.5
    x0 = np.floor(x).astype(np.int64)
    w = (x - x0).astype(np.float32)
    return mx.array(np.clip(x0, 0, n_in - 1).astype(np.int32)), mx.array(np.clip(x0 + 1, 0, n_in - 1).astype(np.int32)), mx.array(w)


_RESIZE_CACHE: dict = {}


def resize_pad_mx(img, size: int = IMG) -> mx.array:
    """resize_pad on the GPU: HWC uint8 (or CHW/HWC float in [0, 1]) -> CHW float32 in [0, 1], same
    arithmetic as the NumPy version (bilinear, align_corners=False, zero pad left and top)."""
    a = np.asarray(img)
    if a.ndim != 3:
        raise ValueError(f"image must be HWC or CHW RGB, got {a.shape}")
    hwc = np.moveaxis(a, 0, -1) if a.shape[0] == 3 and a.shape[-1] != 3 else a
    x = mx.array(np.ascontiguousarray(hwc))
    x = x.astype(mx.float32) / 255.0 if a.dtype == np.uint8 else x.astype(mx.float32)
    h, w = hwc.shape[:2]
    if (h, w) != (size, size):
        ratio = max(w / size, h / size)
        rh, rw = int(h / ratio), int(w / ratio)
        key = (h, w, size)
        if key not in _RESIZE_CACHE:
            _RESIZE_CACHE[key] = (_bilinear_index(rh, h), _bilinear_index(rw, w))
        (y0, y1, wy), (x0, x1, wx) = _RESIZE_CACHE[key]
        rows = mx.take(x, y0, axis=0) * (1 - wy)[:, None, None] + mx.take(x, y1, axis=0) * wy[:, None, None]
        out = mx.take(rows, x0, axis=1) * (1 - wx)[None, :, None] + mx.take(rows, x1, axis=1) * wx[None, :, None]
        x = mx.pad(out, [(size - rh, 0), (size - rw, 0), (0, 0)])
    return x.transpose(2, 0, 1)


def to_chw01(img) -> np.ndarray:
    a = np.asarray(img)
    if a.ndim != 3:
        raise ValueError(f"image must be HWC or CHW RGB, got {a.shape}")
    chw = a if a.shape[0] == 3 else np.moveaxis(a, -1, 0)
    return chw.astype(np.float32) / 255.0 if chw.dtype == np.uint8 else chw.astype(np.float32)


# Checkpoint tensor name prefixes -> our module tree.
RENAME = (
    ("model.vlm_with_expert.vlm.model.vision_model.", "vision."),
    ("model.vlm_with_expert.vlm.model.connector.", "connector."),
    ("model.vlm_with_expert.vlm.model.text_model.", "text."),
    ("model.vlm_with_expert.lm_expert.", "expert."),
    ("model.", ""),
)
TOKENIZER_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
TOKENIZER_REV = "7b375e1b73b11138ff12fe22c8f2822d8fe03467"


@dataclass
class Prefix:
    keys: list
    values: list
    pad: mx.array


class SmolVLA(nn.Module):
    def __init__(self, cfg: dict, dtype=mx.float32):
        super().__init__()
        self.cfg, self.dtype = cfg, dtype
        self.chunk, self.steps = cfg["chunk_size"], cfg["num_steps"]
        self.max_state, self.max_action = cfg["max_state_dim"], cfg["max_action_dim"]
        self.image_keys = [k for k, f in cfg["input_features"].items() if f["type"] == "VISUAL"]
        self.state_dim = cfg["input_features"]["observation.state"]["shape"][0]
        self.action_dim = cfg["output_features"]["action"]["shape"][0]
        self.vision, self.connector, self.text, self.expert = Vision(), Connector(), Text(), Expert()
        self.state_proj = nn.Linear(self.max_state, T_DIM)
        self.action_in_proj = nn.Linear(self.max_action, E_DIM)
        self.action_out_proj = nn.Linear(E_DIM, self.max_action)
        self.action_time_mlp_in = nn.Linear(2 * E_DIM, E_DIM)
        self.action_time_mlp_out = nn.Linear(E_DIM, E_DIM)
        self._velocity = mx.compile(self._velocity_impl)
        self.gpu_preprocess = True
        self.compile_prefix = True
        self._image_tokens_c = mx.compile(self._image_tokens_impl)
        self._text_c = mx.compile(self._text_impl)

    # ------------------------------------------------------------ loading
    def fuse(self):
        """Concatenate q/k/v and gate/up weights so each layer runs fewer, larger matmuls."""
        fused = []
        for layer in self.text.layers:
            fuse_qkv(layer.self_attn)
            layer.mlp.fuse()
            fused += [layer.self_attn._qkv, layer.mlp._gu]
        for layer in self.expert.layers:
            if layer.joint:
                fuse_qkv(layer.self_attn)
                fused.append(layer.self_attn._qkv)
            layer.mlp.fuse()
            fused.append(layer.mlp._gu)
        mx.eval(fused)

    @classmethod
    def load(cls, checkpoint: str | Path, dtype: str = "float32", tokenizer_dir: str | Path | None = None,
             fuse: bool = False):
        ck = Path(checkpoint)
        cfg = json.loads((ck / "config.json").read_text())
        dt = {"float32": mx.float32, "bfloat16": mx.bfloat16, "float16": mx.float16}[dtype]
        m = cls(cfg, dt)
        weights = []
        for name, w in mx.load(str(ck / "model.safetensors")).items():
            if name.endswith("lm_head.weight"):
                continue  # language head: unused for actions
            for a, b in RENAME:
                if name.startswith(a):
                    name = b + name[len(a):]
                    break
            if name.endswith("patch_embedding.weight"):
                w = w.transpose(0, 2, 3, 1)  # OIHW -> OHWI for MLX Conv2d
            weights.append((name, w.astype(dt)))
        m.load_weights(weights, strict=True)
        mx.eval(m.parameters())
        if fuse:
            m.fuse()
        m.eval()
        m._load_processors(ck, tokenizer_dir)
        return m

    def _load_processors(self, ck: Path, tokenizer_dir):
        from tokenizers import Tokenizer

        if tokenizer_dir is None:
            from huggingface_hub import hf_hub_download

            tj = hf_hub_download(TOKENIZER_REPO, "tokenizer.json", revision=TOKENIZER_REV)
            tc = hf_hub_download(TOKENIZER_REPO, "tokenizer_config.json", revision=TOKENIZER_REV)
        else:
            tj, tc = Path(tokenizer_dir) / "tokenizer.json", Path(tokenizer_dir) / "tokenizer_config.json"
        tk = Tokenizer.from_file(str(tj))
        self.tokenizer = tk.compile() if hasattr(tk, "compile") else tk  # tokenizers >= 1.0 encodes via CompiledTokenizer
        self.pad_id = self.tokenizer.token_to_id(json.loads(Path(tc).read_text())["pad_token"])
        # LeRobot's stats processors match keys exactly; a missing key means identity. smolvla_base ships
        # only per-dataset keys ("so100.buffer.action.mean"), so for it both are identity, as in LeRobot.
        def stats(fname, key, dim):
            f = ck / fname
            d = mx.load(str(f)) if f.is_file() else {}
            if f"{key}.mean" in d:
                return np.asarray(d[f"{key}.mean"], np.float32), np.asarray(d[f"{key}.std"], np.float32), True
            return np.zeros(dim, np.float32), np.ones(dim, np.float32), False

        self.state_mean, self.state_std, sn = stats(
            "policy_preprocessor_step_5_normalizer_processor.safetensors", "observation.state", self.state_dim)
        self.action_mean, self.action_std, an = stats(
            "policy_postprocessor_step_0_unnormalizer_processor.safetensors", "action", self.action_dim)
        self.normalization = {"state": "mean_std" if sn else "identity", "action": "mean_std" if an else "identity"}

    # ------------------------------------------------------------ inputs
    def preprocess(self, obs: dict):
        keys = [k for k in self.image_keys if k in obs]
        if not keys:
            raise ValueError(f"no camera image; expected some of {self.image_keys}")
        if self.gpu_preprocess:
            pixels = mx.stack([resize_pad_mx(obs[k]) for k in keys]) * 2.0 - 1.0
        else:
            pixels = mx.array((np.stack([resize_pad(to_chw01(obs[k])) for k in keys]) * 2.0 - 1.0).astype(np.float32))
        task = str(obs.get("task") or "")
        task = task if task.endswith("\n") else task + "\n"
        ids = self.tokenizer.encode(task, add_special_tokens=True).ids[: self.cfg["tokenizer_max_length"]]
        n = self.cfg["tokenizer_max_length"]
        tok = np.full((1, n), self.pad_id, np.int32)
        tok[0, : len(ids)] = ids
        tmask = np.zeros((1, n), bool)
        tmask[0, : len(ids)] = True
        st = (np.asarray(obs["observation.state"], np.float32) - self.state_mean) / (self.state_std + 1e-8)
        st32 = np.zeros((1, self.max_state), np.float32)
        st32[0, : st.shape[0]] = st
        return pixels, mx.array(tok), mx.array(tmask), mx.array(st32)

    # ------------------------------------------------------------ prefix: images, language, state
    def _image_tokens_impl(self, pixels):
        return self.connector(self.vision(pixels.astype(self.dtype)))  # [cameras, 64, 960]

    def image_tokens(self, pixels):
        return (self._image_tokens_c if self.compile_prefix else self._image_tokens_impl)(pixels)

    def _text_impl(self, x, table_c, table_s, mask):
        keys, values = [], []
        for layer in self.text.layers:
            x, k, v = layer(x, (table_c, table_s), mask)
            keys.append(k)
            values.append(v)
        return keys, values

    def prefix(self, pixels, tok, tmask, st32) -> Prefix:
        dt = self.dtype
        img = (self.image_tokens(pixels) * math.sqrt(T_DIM)).reshape(1, -1, T_DIM)
        lang = self.text.embed_tokens(tok) * math.sqrt(T_DIM)
        state = self.state_proj(st32.astype(dt))[:, None]
        x = mx.concatenate([img.astype(dt), lang.astype(dt), state.astype(dt)], axis=1)
        n_img, n_lang = img.shape[1], lang.shape[1]
        pad = mx.concatenate([mx.ones((1, n_img), mx.bool_), tmask, mx.ones((1, 1), mx.bool_)], axis=1)
        # Prefix-LM blocks: images and language see each other, the state token starts a new block.
        flags = mx.concatenate([mx.zeros((1, n_img + n_lang), mx.int32), mx.ones((1, 1), mx.int32)], axis=1)
        cum = mx.cumsum(flags, axis=1)
        att = (cum[:, None, :] <= cum[:, :, None]) & pad[:, None, :] & pad[:, :, None]
        table = rope_table(mx.cumsum(pad.astype(mx.int32), axis=1) - 1)
        mask = additive(att, dt)
        keys, values = (self._text_c if self.compile_prefix else self._text_impl)(x, table[0], table[1], mask)
        return Prefix(list(keys), list(values), pad)

    # ------------------------------------------------------------ action expert
    def expert_inputs(self, p: Prefix) -> dict:
        """Everything the velocity field needs that does not change across Euler steps."""
        dt, n = self.dtype, self.chunk
        b, s = p.pad.shape
        valid = mx.sum(p.pad.astype(mx.int32), axis=1, keepdims=True)
        seen = mx.broadcast_to(p.pad[:, None, :], (b, n, s))
        causal = mx.broadcast_to(mx.tril(mx.ones((n, n), mx.bool_))[None], (b, n, n))
        ck, cv = [], []
        for i, layer in enumerate(self.expert.layers):
            if layer.joint:
                ck.append(None)
                cv.append(None)
                continue
            flat = lambda t: t.transpose(0, 2, 1, 3).reshape(b, s, KV_HEADS * HEAD)
            ck.append(heads(layer.self_attn.k_proj(flat(p.keys[i])), KV_HEADS))
            cv.append(heads(layer.self_attn.v_proj(flat(p.values[i])), KV_HEADS))
        return {
            "keys": p.keys, "values": p.values, "ck": [c for c in ck if c is not None], "cv": [c for c in cv if c is not None],
            "joint_table": rope_table(valid + mx.arange(n)[None]),
            "cross_table": rope_table(mx.broadcast_to(mx.arange(n)[None], (b, n))),
            "joint_mask": additive(mx.concatenate([seen, causal], axis=2), dt),
            "cross_mask": additive(seen, dt),
        }

    def _velocity_impl(self, x, t, c):
        dt = self.dtype
        a = self.action_in_proj(x.astype(dt))
        te = mx.broadcast_to(time_embedding(t).astype(dt)[:, None], a.shape)
        h = self.action_time_mlp_out(nn.silu(self.action_time_mlp_in(mx.concatenate([a, te], axis=2))))
        j = 0
        for i, layer in enumerate(self.expert.layers):
            at = layer.self_attn
            nrm = layer.input_layernorm(h)
            if layer.joint:
                q, k, v = qkv(at, nrm)
                q = rope(heads(q, T_HEADS), c["joint_table"])
                k = mx.concatenate([c["keys"][i], rope(heads(k, KV_HEADS), c["joint_table"])], axis=2)
                v = mx.concatenate([c["values"][i], heads(v, KV_HEADS)], axis=2)
                o = mx.fast.scaled_dot_product_attention(q, k, v, scale=HEAD**-0.5, mask=c["joint_mask"])
            else:
                q = rope(heads(at.q_proj(nrm), T_HEADS), c["cross_table"])
                o = mx.fast.scaled_dot_product_attention(q, c["ck"][j], c["cv"][j], scale=HEAD**-0.5, mask=c["cross_mask"])
                j += 1
            h = h + at.o_proj(merge(o))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return self.action_out_proj(self.expert.norm(h)).astype(mx.float32)

    def _sample_impl(self, c: dict, noise: mx.array) -> mx.array:
        x, dt = noise.astype(mx.float32), -1.0 / self.steps
        for k in range(self.steps):
            t = mx.full((x.shape[0],), 1.0 + k * dt, mx.float32)
            x = x + dt * self._velocity_impl(x, t, c)
        return x

    def sample(self, c: dict, noise: mx.array) -> mx.array:
        """Forward Euler from t=1 (noise) to t=0, `steps` steps (one compiled graph when compile_prefix)."""
        if self.compile_prefix:
            if not hasattr(self, "_sample_c"):
                self._sample_c = mx.compile(self._sample_impl)
            return self._sample_c(c, noise)
        x, dt = noise.astype(mx.float32), -1.0 / self.steps
        for k in range(self.steps):
            t = mx.full((x.shape[0],), 1.0 + k * dt, mx.float32)
            x = x + dt * self._velocity(x, t, c)
        return x

    # ------------------------------------------------------------ public
    def predict_chunk(self, obs: dict, noise=None, seed: int | None = None):
        """One action chunk: (normalized [chunk, action_dim], robot units [chunk, action_dim])."""
        p = self.prefix(*self.preprocess(obs))
        c = self.expert_inputs(p)
        if noise is None:
            key = mx.random.key(seed) if seed is not None else None
            noise = mx.random.normal((1, self.chunk, self.max_action), key=key)
        x = self.sample(c, mx.array(noise))
        mx.eval(x)
        norm = np.asarray(x[0, :, : self.action_dim])
        return norm, norm * self.action_std + self.action_mean
