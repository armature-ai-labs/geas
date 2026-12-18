# SPDX-License-Identifier: Apache-2.0
"""Measure the link between Macs for multi-Mac training (run by `geas cluster check` through mlx.launch).

Times MLX's all-reduce for the walking policy's update size (about 0.45M floats, 1.8 MB) and a tiny
message (latency), then estimates the cost per training iteration of each sync mode:
  exact: 20 all-reduces of the gradients per iteration (5 epochs x 4 minibatches);
  light: one all-reduce of weights + Adam state (3x the policy size) per iteration.
"""

import argparse
import json
import socket
import time

import mlx.core as mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floats", type=int, default=450_000, help="policy size (walking: ~0.45M)")
    ap.add_argument("--reps", type=int, default=30)
    a = ap.parse_args()
    g = mx.distributed.init()
    if g.size() < 2:
        raise SystemExit("run through mlx.launch with two or more processes (geas cluster check)")

    def timed(n, reps):
        x = mx.ones((n,), dtype=mx.float32)
        mx.eval(mx.distributed.all_sum(x, group=g, stream=mx.cpu))  # warm up the connections
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            mx.eval(mx.distributed.all_sum(x, group=g, stream=mx.cpu))
            ts.append(time.perf_counter() - t0)
        ts.sort()
        return ts[len(ts) // 2]

    small = timed(16, a.reps)
    big = timed(a.floats, a.reps)
    light = timed(3 * a.floats, max(5, a.reps // 3))
    # Check the reduction itself: the sum of ranks.
    r = mx.distributed.all_sum(mx.array([float(g.rank())]), group=g, stream=mx.cpu).item()
    ok = abs(r - sum(range(g.size()))) < 1e-6
    if g.rank() == 0:
        mb = a.floats * 4 / 1e6
        print(json.dumps({
            "ranks": g.size(), "host": socket.gethostname(), "sum_check": ok,
            "latency_ms": round(small * 1e3, 3),
            "allreduce_ms": round(big * 1e3, 2), "policy_mb": round(mb, 2),
            "effective_gb_s": round(mb / 1e3 / big, 3),
            "exact_ms_per_iteration": round(20 * big * 1e3, 1),
            "light_ms_per_iteration": round(light * 1e3, 1),
        }), flush=True)


if __name__ == "__main__":
    main()
