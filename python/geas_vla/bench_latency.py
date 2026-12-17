# SPDX-License-Identifier: Apache-2.0
"""Latency and accuracy of SmolVLA inference variants on this Mac (run on an idle GPU).

Each variant runs the same two-camera 640x480 observations with the same noise. Accuracy is the
action chunk's difference from the fp32 reference path (NumPy preprocessing, nothing compiled),
relative to the reference chunk's spread. Timing is per stage, median of --runs after warm-up.

  .venv-serve/bin/python -m geas_vla.bench_latency --model ../models/smolvla_base
"""

import argparse
import json
import time

import mlx.core as mx
import numpy as np

from geas_vla.smolvla import SmolVLA

VARIANTS = [  # name, dtype, GPU preprocessing, compiled prefix + one-graph denoise, fused q/k/v and gate/up
    ("fp32 reference", "float32", False, False, False),
    ("fp32 fast", "float32", True, True, True),
    ("bf16 reference path", "bfloat16", False, False, False),
    ("bf16 fast", "bfloat16", True, True, True),
    ("fp16 compiled", "float16", True, True, False),
    ("fp16 fast", "float16", True, True, True),
]


def obs_set(n, cams, seed=11):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        o = {c: rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for c in cams}
        o["observation.state"] = rng.uniform(-1, 1, 6).astype(np.float32)
        o["task"] = "Pick up the red cube and place it in the box."
        out.append(o)
    return out


def timed(m, o, noise):
    t0 = time.perf_counter()
    inp = m.preprocess(o)
    mx.eval(inp)
    t1 = time.perf_counter()
    img = m.image_tokens(inp[0])
    mx.eval(img)
    t2 = time.perf_counter()
    p = m.prefix(*inp)  # includes vision again; subtract below
    c = m.expert_inputs(p)
    mx.eval(c)
    t3 = time.perf_counter()
    x = m.sample(c, noise)
    mx.eval(x)
    t4 = time.perf_counter()
    return {"preprocess": t1 - t0, "vision": t2 - t1, "decoder": (t3 - t2) - (t2 - t1), "denoise": t4 - t3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    obs = obs_set(4, ["observation.images.camera1", "observation.images.camera2"])
    noise = mx.random.normal((1, 50, 32), key=mx.random.key(5))
    ref, results = None, []
    for name, dtype, gpu_pre, comp, fuse in VARIANTS:
        m = SmolVLA.load(a.model, dtype=dtype, fuse=fuse)
        m.gpu_preprocess, m.compile_prefix = gpu_pre, comp
        chunks = [m.predict_chunk(o, noise=noise)[0] for o in obs]
        if ref is None:
            ref = chunks
        spread = float(np.mean([np.std(r) for r in ref]))
        err = max(float(np.abs(c - r).max()) for c, r in zip(chunks, ref)) / spread
        mean_err = float(np.mean([np.abs(c - r).mean() for c, r in zip(chunks, ref)])) / spread
        for _ in range(3):
            m.predict_chunk(obs[0], noise=noise)
        end = []
        stages = {k: [] for k in ("preprocess", "vision", "decoder", "denoise")}
        for i in range(a.runs):
            o = obs[i % len(obs)]
            t0 = time.perf_counter()
            m.predict_chunk(o, noise=noise)
            end.append((time.perf_counter() - t0) * 1e3)
            if i < 8:
                for k, v in timed(m, o, noise).items():
                    stages[k].append(v * 1e3)
        r = {"variant": name, "end_to_end_ms": float(np.median(end)),
             **{k + "_ms": float(np.median(v)) for k, v in stages.items()},
             "max_err_rel": err, "mean_err_rel": mean_err}
        results.append(r)
        print(f"{name:22s} {r['end_to_end_ms']:6.1f} ms  (pre {r['preprocess_ms']:4.1f}, vision {r['vision_ms']:5.1f}, "
              f"decoder {r['decoder_ms']:5.1f}, denoise {r['denoise_ms']:5.1f})  max err {err:.2e}, mean {mean_err:.2e}", flush=True)
        del m
        mx.clear_cache()
    if a.json:
        json.dump(results, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
