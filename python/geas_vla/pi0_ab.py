# SPDX-License-Identifier: Apache-2.0
"""A/B one pi0 speed change on identical inputs: same actions, and interleaved timing so a busy GPU
affects both sides equally.

  .venv-serve/bin/python -m geas_vla.pi0_ab --model ../models/pi0_base --flag TRIM_TEXT [--dtype float32]
"""

import argparse
import statistics
import time

import mlx.core as mx
import numpy as np

from geas_vla import pi0 as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--flag", default="TRIM_TEXT", help="module flag in geas_vla.pi0 to switch off/on")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--cameras", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=8)
    a = ap.parse_args()
    m = P.Pi0.load(a.model, dtype=a.dtype)
    rng = np.random.default_rng(0)
    obs = {k: rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for k in m.image_keys[:a.cameras]}
    obs["observation.state"] = rng.normal(0, 20, 6).astype(np.float32)
    obs["task"] = "Pick up the red cube and place it in the box"
    noise = rng.normal(0, 1, (1, P.CHUNK, P.MAX_DIM)).astype(np.float32)
    out, times = {}, {False: [], True: []}
    for on in (False, True):  # warm up (compile) both shapes
        setattr(P, a.flag, on)
        out[on] = m.predict_chunk(obs, noise=noise)[0]
    for _ in range(a.rounds):
        for on in (False, True):
            setattr(P, a.flag, on)
            t0 = time.perf_counter()
            m.predict_chunk(obs, noise=noise)
            times[on].append((time.perf_counter() - t0) * 1e3)
    d = np.abs(out[True] - out[False])
    rel = d.mean() / (np.abs(out[False]).mean() + 1e-12)
    off, on = statistics.median(times[False]), statistics.median(times[True])
    print(f"{a.flag}: actions differ by {rel:.2e} mean rel (max abs {d.max():.2e})")
    print(f"  off {off:.0f} ms   on {on:.0f} ms   ({(1 - on / off) * 100:+.1f}% faster), {a.cameras} cameras, {a.dtype}")
    tol = 1e-4 if a.dtype == "float32" else 2e-2
    print("PASS" if rel < tol else "FAIL")


if __name__ == "__main__":
    main()
