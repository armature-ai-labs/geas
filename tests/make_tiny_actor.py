"""Write crates/geas-core/tests/data/tiny_actor.npz: a tiny random actor in the MLX checkpoint layout,
some observations, and what python/gpu_replay.py's Policy answers. The Rust policy must agree.

  .venv-mlx/bin/python tests/make_tiny_actor.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from gpu_replay import Policy  # noqa: E402

out = ROOT / "crates/geas-core/tests/data/tiny_actor.npz"
out.parent.mkdir(parents=True, exist_ok=True)
r = np.random.default_rng(0)
f = lambda *s: r.normal(size=s).astype(np.float32)  # noqa: E731
w = {
    "actor_norm.mean": f(1, 3), "actor_norm.std": np.abs(f(1, 3)), "actor_norm.count": np.int32(5),
    "actor.mlp.layers.0.weight": f(4, 3), "actor.mlp.layers.0.bias": f(4),
    "actor.mlp.layers.1.weight": f(2, 4), "actor.mlp.layers.1.bias": f(2),
    "obs": f(8, 3),
}
np.savez(out, **w)
w["act"] = Policy(str(out))(w["obs"])
np.savez(out, **w)
print(out, out.stat().st_size, "bytes")
