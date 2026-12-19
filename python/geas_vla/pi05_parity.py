"""Layer-by-layer check of Geas's Rust pi0.5 (crates/geas-vla) against LeRobot's PyTorch Pi05Policy.

    python pi05_parity.py inputs IN_DIR [--seed 0]                    # fixed inputs (numpy only)
    .venv-piref/bin/python pi05_parity.py ref CKPT_DIR IN_DIR REF_DIR  # PyTorch, float32, CPU
    target/release/pi05_check MODEL.gguf IN_DIR OURS_DIR               # Rust on ggml
    python pi05_parity.py diff IN_DIR REF_DIR OURS_DIR                 # cosine per stage

The inputs and the PyTorch forward follow QVAC's dump_pi05_activations.py (Apache-2.0, Tether):
3 cameras of 224x224 in [-1, 1], 64 valid token ids out of 200, unit Gaussian noise, 10 Euler steps.
Files are raw little-endian arrays so the Rust side needs no parser.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

CAMS, IMG, TOK, VALID, HORIZON, ADIM, STEPS, VOCAB = 3, 224, 200, 64, 50, 32, 10, 257_152


def inputs(out: Path, seed: int = 0):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    images = rng.uniform(-1, 1, (CAMS, 3, IMG, IMG)).astype(np.float32)
    _state = rng.uniform(-1, 1, (32,)).astype(np.float32)  # drawn to keep QVAC's sequence; pi0.5 puts state in the prompt
    tokens = np.zeros(TOK, np.int32)
    tokens[:VALID] = rng.integers(1, VOCAB, VALID, dtype=np.int64).astype(np.int32)
    mask = np.zeros(TOK, np.uint8)
    mask[:VALID] = 1
    noise = rng.standard_normal((HORIZON, ADIM)).astype(np.float32)
    for name, a in [("images.f32", images), ("tokens.i32", tokens), ("mask.u8", mask), ("noise.f32", noise)]:
        a.tofile(out / name)
    print(f"wrote inputs to {out}")


def ref(ckpt: Path, inp: Path, out: Path):
    import torch
    import torch.nn.functional as F
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy, create_sinusoidal_pos_embedding, make_att_2d_masks
    from lerobot.utils.constants import OPENPI_ATTENTION_MASK_VALUE
    import copy

    torch.manual_seed(0)
    out.mkdir(parents=True, exist_ok=True)
    policy = PI05Policy.from_pretrained(str(ckpt)).to("cpu", torch.float32).eval()
    m = policy.model
    pawe = m.paligemma_with_expert
    pawe.paligemma.model.language_model.config._attn_implementation = "eager"
    pawe.gemma_expert.model.config._attn_implementation = "eager"

    images = np.fromfile(inp / "images.f32", np.float32).reshape(CAMS, 3, IMG, IMG)
    tokens = torch.from_numpy(np.fromfile(inp / "tokens.i32", np.int32)).long()[None]
    mask = torch.from_numpy(np.fromfile(inp / "mask.u8", np.uint8).astype(bool))[None]
    noise = torch.from_numpy(np.fromfile(inp / "noise.f32", np.float32).reshape(HORIZON, ADIM))[None]

    with torch.no_grad():
        feats = [pawe.embed_image(torch.from_numpy(images[i])[None]) for i in range(CAMS)]
        lang = pawe.embed_language_tokens(tokens)
        lang = lang * math.sqrt(lang.shape[-1])
        embs = torch.cat([*feats, lang], 1)
        pad = torch.cat([torch.ones(1, f.shape[1], dtype=torch.bool) for f in feats] + [mask], 1)
        att2d = make_att_2d_masks(pad, torch.zeros_like(pad))
        pos = torch.cumsum(pad, 1) - 1
        att4 = torch.where(att2d[:, None], torch.zeros(1), torch.tensor(OPENPI_ATTENTION_MASK_VALUE, dtype=torch.float32))
        _, pkv = pawe.forward(attention_mask=att4, position_ids=pos, past_key_values=None, inputs_embeds=[embs, None], use_cache=True)

        valid = int(pad.sum())  # images + valid tokens; the pads sit at the end and are masked out
        np.concatenate([f[0].numpy() for f in feats]).astype(np.float32).tofile(out / "vision.f32")
        lang[0, :VALID].numpy().astype(np.float32).tofile(out / "lang.f32")
        ks = np.stack([pkv.layers[i].keys[0, 0, :valid].numpy() for i in range(len(pkv.layers))])
        vs = np.stack([pkv.layers[i].values[0, 0, :valid].numpy() for i in range(len(pkv.layers))])
        ks.astype(np.float32).tofile(out / "keys.f32")
        vs.astype(np.float32).tofile(out / "values.f32")

        dt = -1.0 / STEPS
        x = noise
        for s in range(STEPS):
            t = torch.tensor(1.0 + s * dt).expand(1)
            v = m.denoise_step(prefix_pad_masks=pad, past_key_values=copy.deepcopy(pkv), x_t=x, timestep=t)
            if s == 0:
                v[0].numpy().astype(np.float32).tofile(out / "v_first.f32")
            x = x + dt * v
        x[0].numpy().astype(np.float32).tofile(out / "actions.f32")
    print(f"wrote PyTorch taps to {out}")


def diff(inp: Path, ref_dir: Path, ours: Path):
    def cos(a, b):
        a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    rows = []
    for name in ["vision", "lang", "keys", "values", "v_first", "actions"]:
        a = np.fromfile(ref_dir / f"{name}.f32", np.float32)
        b = np.fromfile(ours / f"{name}.f32", np.float32)
        if a.size != b.size:
            rows.append((name, None, None, f"size {a.size} vs {b.size}"))
            continue
        rows.append((name, cos(a, b), float(np.abs(a - b).max()), ""))
    if (ref_dir / "keys.f32").exists():
        a = np.fromfile(ref_dir / "keys.f32", np.float32)
        b = np.fromfile(ours / "keys.f32", np.float32)
        if a.size == b.size:
            a, b = a.reshape(18, -1), b.reshape(18, -1)
            worst = min(range(18), key=lambda l: cos(a[l], b[l]))
            rows.append((f"keys, worst layer ({worst})", cos(a[worst], b[worst]), float(np.abs(a[worst] - b[worst]).max()), ""))
    ok = True
    for name, c, e, note in rows:
        if c is None:
            print(f"{name:26s} {note}")
            ok = False
        else:
            flag = "ok" if c > 0.999 else "BELOW 0.999"
            ok &= c > 0.999
            print(f"{name:26s} cos {c:.6f}  max abs {e:.3e}  {flag}")
    t = ours / "timing.json"
    if t.exists():
        print("timing:", t.read_text())
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "inputs":
        inputs(Path(sys.argv[2]), int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0)
    elif cmd == "ref":
        ref(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    elif cmd == "diff":
        sys.exit(0 if diff(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])) else 1)
    else:
        sys.exit(__doc__)
