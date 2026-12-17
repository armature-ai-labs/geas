# SPDX-License-Identifier: Apache-2.0
"""Per-stage latency of geas_vla.SmolVLA on this Mac: preprocess, vision+connector, prefix, expert setup, 10-step sampling.
  .venv-mlx/bin/python python/geas_vla/profile_stages.py CK inputs.npz [float32|bfloat16|float16] [cameras]"""

import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geas_vla.compare import CAMS, obs_of  # noqa: E402
from geas_vla.smolvla import SmolVLA  # noqa: E402


def med(fn, n=12, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e3


ck, inp = sys.argv[1], dict(np.load(sys.argv[2]))
dtype = sys.argv[3] if len(sys.argv) > 3 else "float32"
cams = int(sys.argv[4]) if len(sys.argv) > 4 else 2
m = SmolVLA.load(ck, dtype="float32" if dtype == "float16" else dtype)
if dtype == "float16":
    m.dtype = mx.float16
    m.update(__import__("mlx.utils", fromlist=["tree_map"]).tree_map(lambda a: a.astype(mx.float16), m.parameters()))
obs = obs_of(inp)
for k in CAMS[cams:]:
    obs.pop(k)
noise = mx.array(inp["noise"])
pix, tok, tm, st = m.preprocess(obs)
p = m.prefix(pix, tok, tm, st)
c = m.expert_inputs(p)
r = {
    "preprocess": med(lambda: m.preprocess(obs)),
    "vision+connector": med(lambda: mx.eval(m.image_tokens(pix))),
    "prefix (incl. vision)": med(lambda: mx.eval(m.prefix(pix, tok, tm, st).keys)),
    "expert setup": med(lambda: mx.eval(m.expert_inputs(p))),
    "one velocity": med(lambda: mx.eval(m._velocity(noise, mx.array([1.0]), c))),
    "10-step sample": med(lambda: mx.eval(m.sample(c, noise))),
    "total chunk": med(lambda: mx.eval(m.sample(m.expert_inputs(m.prefix(*m.preprocess(obs))), noise))),
}
print(dtype, f"cameras={cams}", " | ".join(f"{k} {v:.1f} ms" for k, v in r.items()))
