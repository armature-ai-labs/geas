# SPDX-License-Identifier: Apache-2.0
"""Check geas_vla/pi0.py (MLX) against LeRobot 0.6.1's PyTorch pi0 on the same inputs, stage by stage.

  1. reference (PyTorch, CPU, float32), needs .venv-piref (transformers 5.5):
     .venv-piref/bin/python -m geas_vla.pi0_check --reference --model ../models/pi0_base --out ../runs/pi0_ref.npz
  2. MLX, from the serving environment:
     .venv-serve/bin/python -m geas_vla.pi0_check --model ../models/pi0_base --ref ../runs/pi0_ref.npz

Inputs: three 224x224 cameras (random, in [-1, 1]), a random 32-dim state, fixed task token ids
(the tokenizer is not needed for the check), fixed noise. Compared: image tokens, task embeddings,
prefix keys/values of the first and last layer, the first velocity (t = 1) and the final chunk.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

TOKENS = [2, 9413, 908, 573, 3118, 28660, 578, 2040, 665, 575, 573, 3741, 235265, 108]  # 14 ids, rest padding


def inputs(seed=0):
    r = np.random.default_rng(seed)
    imgs = [r.uniform(-1, 1, (1, 224, 224, 3)).astype(np.float32) for _ in range(3)]
    state = r.normal(0, 1, (1, 32)).astype(np.float32)
    tok = np.zeros((1, 48), np.int64)
    tok[0, :len(TOKENS)] = TOKENS
    mask = np.zeros((1, 48), bool)
    mask[0, :len(TOKENS)] = True
    noise = r.normal(0, 1, (1, 50, 32)).astype(np.float32)
    return imgs, state, tok, mask, noise


def reference(a):
    import torch
    from lerobot.policies.pi0.modeling_pi0 import PI0Policy, make_att_2d_masks, prepare_attention_masks_4d

    torch.set_grad_enabled(False)
    t0 = time.time()
    from lerobot.configs.policies import PreTrainedConfig

    cfg = PreTrainedConfig.from_pretrained(a.model)
    cfg.device = "cpu"  # float32 on the CPU: the reference, and the GPU stays free
    pol = PI0Policy.from_pretrained(a.model, config=cfg)
    pol.eval()
    m = pol.model
    print(f"reference loaded in {time.time() - t0:.0f} s, dtype {next(m.parameters()).dtype}")
    imgs, state, tok, mask, noise = inputs()
    timgs = [torch.from_numpy(i).permute(0, 3, 1, 2).contiguous() for i in imgs]
    tmasks = [torch.ones(1, dtype=torch.bool) for _ in imgs]
    ttok, tmask = torch.from_numpy(tok), torch.from_numpy(mask)
    tstate, tnoise = torch.from_numpy(state), torch.from_numpy(noise)
    t0 = time.time()
    embs, pad, att = m.embed_prefix(timgs, tmasks, ttok, tmask)
    att2 = make_att_2d_masks(pad, att)
    pos = torch.cumsum(pad, dim=1) - 1
    _, past = m.paligemma_with_expert.forward(attention_mask=prepare_attention_masks_4d(att2), position_ids=pos,
                                              past_key_values=None, inputs_embeds=[embs, None], use_cache=True)
    layers = getattr(past, "layers", None)
    kv = (lambda i: (layers[i].keys, layers[i].values)) if layers is not None else (lambda i: past[i][:2])
    k0, v0 = kv(0)
    k17, v17 = kv(17)
    v_first = m.denoise_step(tstate, pad, past, tnoise, torch.ones(1))
    actions = m.sample_actions(timgs, tmasks, ttok, tmask, tstate, noise=tnoise)
    print(f"reference forward in {time.time() - t0:.0f} s")
    f = lambda x: x.detach().float().numpy()  # noqa: E731
    np.savez(a.out, prefix=f(embs), pad=f(pad), k0=f(k0), v0=f(v0), k17=f(k17), v17=f(v17),
             v_first=f(v_first), actions=f(actions))
    print("wrote", a.out)


def check(a):
    import mlx.core as mx

    from geas_vla.pi0 import Pi0

    ref = np.load(a.ref)
    imgs, state, tok, mask, noise = inputs()
    rel = lambda x, y: float(np.abs(x - y).max() / (np.abs(y).max() + 1e-12))  # noqa: E731
    mean_rel = lambda x, y: float(np.abs(x - y).mean() / (np.abs(y).mean() + 1e-12))  # noqa: E731
    ok = True
    for dtype in a.dtypes.split(","):
        t0 = time.time()
        m = Pi0.load(a.model, dtype=dtype)
        print(f"\n== MLX {dtype} (loaded in {time.time() - t0:.0f} s)")
        mi = [mx.array(i) for i in imgs]
        x, pad = m.embed_prefix(mi, [True] * 3, mx.array(tok.astype(np.int32)), mx.array(mask))
        cache = m.prefill(x, pad)
        v1 = m.velocity(cache, pad, mx.array(state), mx.array(noise), 1.0)
        acts = m.sample(mi, [True] * 3, mx.array(tok.astype(np.int32)), mx.array(mask), mx.array(state), mx.array(noise))
        mx.eval(x, v1, acts, *[c for kv in cache for c in kv])
        np_ = lambda t: np.array(t.astype(mx.float32))  # noqa: E731
        rows = [
            ("image tokens (camera 1)", np_(x)[:, :256], ref["prefix"][:, :256]),
            ("task embeddings", np_(x)[:, 768:768 + 14], ref["prefix"][:, 768:768 + 14]),
            ("prefix keys, layer 1", np_(cache[0][0]), ref["k0"]),
            ("prefix values, layer 1", np_(cache[0][1]), ref["v0"]),
            ("prefix keys, layer 18", np_(cache[17][0]), ref["k17"]),
            ("prefix values, layer 18", np_(cache[17][1]), ref["v17"]),
            ("first velocity (t = 1)", np_(v1), ref["v_first"]),
            ("action chunk (10 steps)", np_(acts), ref["actions"]),
        ]
        tol = 1e-3 if dtype == "float32" else 5e-2
        for name, mine, theirs in rows:
            if mine.shape != theirs.shape:
                print(f"  {name}: shape {mine.shape} vs reference {theirs.shape}  FAIL")
                ok = False
                continue
            r, mr = rel(mine, theirs), mean_rel(mine, theirs)
            good = mr < tol
            ok &= good
            print(f"  {name:26s} max rel {r:.2e}  mean rel {mr:.2e}  {'ok' if good else 'FAIL'}")
        # Speed: one chunk with a warm GPU.
        for _ in range(2):
            mx.eval(m.sample(mi, [True] * 3, mx.array(tok.astype(np.int32)), mx.array(mask), mx.array(state), mx.array(noise)))
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            mx.eval(m.sample(mi, [True] * 3, mx.array(tok.astype(np.int32)), mx.array(mask), mx.array(state), mx.array(noise)))
            ts.append((time.perf_counter() - t0) * 1e3)
        print(f"  chunk time, 3 cameras: median {sorted(ts)[2]:.0f} ms")
        del m
    print("\nPASS" if ok else "\nFAIL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--out", default="pi0_ref.npz")
    ap.add_argument("--ref", default="pi0_ref.npz")
    ap.add_argument("--dtypes", default="float32,float16")
    a = ap.parse_args()
    reference(a) if a.reference else check(a)


if __name__ == "__main__":
    main()
