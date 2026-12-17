# SPDX-License-Identifier: Apache-2.0
"""Check Geas's SmolVLA (python/geas_vla/smolvla.py, MLX 0.32.5) against mlx-smolvla 0.1.2.

The two need different MLX versions, so each runs in its own venv and writes its stage outputs
for the same inputs and noise to an .npz; `diff` compares them.

  python compare.py inputs OUT/inputs.npz                      # any Python with numpy
  .venv-smolvla-ref/bin/python compare.py ref  CK OUT/inputs.npz OUT/ref.npz
  .venv-mlx/bin/python         compare.py ours CK OUT/inputs.npz OUT/ours.npz [float32|bfloat16]
  python compare.py diff OUT/ref.npz OUT/ours.npz
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

TASK = "Pick up the red cube and place it in the box."
CAMS = ["observation.images.camera1", "observation.images.camera2"]


def make_inputs(out):
    r = np.random.default_rng(7)
    np.savez(out, camera1=r.integers(0, 256, (480, 640, 3), dtype=np.uint8),
             camera2=r.integers(0, 256, (480, 640, 3), dtype=np.uint8),
             state=r.normal(0, 1, 6).astype(np.float32),
             noise=r.normal(0, 1, (1, 50, 32)).astype(np.float32))


def obs_of(inp):
    return {CAMS[0]: inp["camera1"], CAMS[1]: inp["camera2"], "observation.state": inp["state"], "task": TASK}


def timed(fn, n=15, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e3, float(np.percentile(ts, 90)) * 1e3


def run_ref(ck, inp_path, out):
    import mlx.core as mx
    from mlx_smolvla.flow import euler_sample
    from mlx_smolvla.language import pad_state_to_width
    from mlx_smolvla.policy import SmolVLAMLX

    inp = dict(np.load(inp_path))
    obs, noise = obs_of(inp), mx.array(inp["noise"])
    res, timing = {}, {}
    for dtype in ["bfloat16", "float32"]:  # float32 last: its stage outputs are the ones saved
        pol = SmolVLAMLX.from_pretrained(Path(ck), dtype=dtype, execution_mode="production")
        with mx.stream(pol.execution_device):
            def chunk():
                a = pol.predict_action_chunk(obs, noise=noise)
                mx.eval(a)
                return a
            timing[dtype] = timed(chunk)
            p = pol.preprocessor(obs)
            vis = pol.vision(p.pixel_values, p.pixel_attention_mask)
            img = pol.connector(vis)
            se = pol.state_proj(pad_state_to_width(p.state, width=32))[:, None, :]
            cache = pol.language.encode_prefix(pol.language.build_prefix(p, img, se))
            v0 = pol.expert.denoise(cache, noise, mx.array([1.0], mx.float32)).velocity
            final = euler_sample(lambda x, t: pol.expert.denoise(cache, x, t).velocity, noise, num_steps=10)
            res = {"pixels": p.pixel_values, "vision": vis, "image_tokens": img, "k0": cache.keys[0],
                   "k15": cache.keys[15], "v15": cache.values[15], "velocity0": v0, "chunk": final[:, :, :6],
                   "chunk_robot": pol.preprocessor.unnormalize_actions(final[:, :, :6])}
            mx.eval(res)
    np.savez(out, **{k: np.asarray(v.astype(mx.float32)) for k, v in res.items()})
    Path(str(out) + ".json").write_text(json.dumps({"mlx": mx.__version__, "timing_ms": timing}))
    print(json.dumps({"ref_mlx": mx.__version__, "timing_ms": timing}))


def run_ours(ck, inp_path, out, dtype="float32"):
    import mlx.core as mx

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from geas_vla.smolvla import SmolVLA

    inp = dict(np.load(inp_path))
    obs, noise = obs_of(inp), mx.array(inp["noise"])
    timing = {}
    for dt in ["bfloat16", "float32"] if dtype == "float32" else [dtype]:
        m = SmolVLA.load(ck, dtype=dt)

        def chunk():
            p = m.prefix(*m.preprocess(obs))
            x = m.sample(m.expert_inputs(p), noise)
            mx.eval(x)
            return x
        timing[dt] = timed(chunk)
    pix, tok, tmask, st = m.preprocess(obs)
    vis = m.vision(pix.astype(m.dtype))
    img = m.connector(vis)
    p = m.prefix(pix, tok, tmask, st)
    c = m.expert_inputs(p)
    v0 = m._velocity(noise, mx.array([1.0], mx.float32), c)
    final = m.sample(c, noise)
    res = {"pixels": pix, "vision": vis, "image_tokens": img, "k0": p.keys[0], "k15": p.keys[15],
           "v15": p.values[15], "velocity0": v0, "chunk": final[:, :, :6],
           "chunk_robot": final[:, :, :6] * mx.array(m.action_std) + mx.array(m.action_mean)}
    mx.eval(res)
    np.savez(out, **{k: np.asarray(v.astype(mx.float32)) for k, v in res.items()})
    Path(str(out) + ".json").write_text(json.dumps({"mlx": mx.__version__, "timing_ms": timing}))
    print(json.dumps({"ours_mlx": mx.__version__, "timing_ms": timing}))


def diff(a_path, b_path):
    a, b = np.load(a_path), np.load(b_path)
    for k in a.files:
        x, y = a[k].astype(np.float64), b[k].astype(np.float64)
        if x.shape != y.shape:
            print(f"{k:14s} SHAPE {x.shape} vs {y.shape}")
            continue
        d = np.abs(x - y)
        rel = d.max() / max(np.abs(x).max(), 1e-12)
        print(f"{k:14s} shape {str(x.shape):18s} max|ref| {np.abs(x).max():9.4g}  max|diff| {d.max():9.3g}  mean|diff| {d.mean():9.3g}  rel {rel:8.2e}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "inputs":
        make_inputs(sys.argv[2])
    elif cmd == "ref":
        run_ref(*sys.argv[2:5])
    elif cmd == "ours":
        run_ours(*sys.argv[2:6])
    elif cmd == "diff":
        diff(sys.argv[2], sys.argv[3])
