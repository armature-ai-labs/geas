"""Paired transfer check: one walking policy, the same episodes, two physics engines.

Every env starts from the same state in both, with the same commands, pushes and observation
noise (the env's random stream is re-seeded alike, and the command delay is fixed so the CPU
servo draws nothing from it). Only the physics differs. Each env runs its first episode; the
report lists the episodes that end differently (a fall in one engine only) and how long the two
runs of an episode stay together.

Two pairings are run side by side, in lockstep:
  control  CPU MuJoCo vs CPU MuJoCo with every env's first velocity nudged by --nudge.
           Walking is chaotic, so even this drifts apart; it sets the floor.
  test     CPU MuJoCo vs Geas GPU physics.
Walking is chaotic: even the control's runs come apart within seconds and some episodes end
differently, so the share of episodes with the same outcome says little. The verdict is the
split of falls that happen in one engine only (McNemar's exact test): about even when the
physics agrees, lopsided when one engine makes falls more likely. The check fails when the
test split's p-value is below --alpha (0.01). Episodes that fall in one engine only are listed
by env index, to replay and compare step by step (sens_check compares single steps).

The idea is from metamorphysics/mmp_sgs_uwlab (docs/port_report.md, section 5).

  .venv-mlx/bin/python python/transfer_check.py runs/<run>/model_3000.npz --envs 1024
"""

import argparse
import ctypes
import json
import math
import sys
import time

import numpy as np

from armature_np import ArmatureNumpyEnv
from geas_task import add_task_arg
from gpu_replay import NJ, PARAMS, RB, Policy

LIN, ANG, GRAV, JPOS = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 9 + NJ)
CMD = slice(9 + 3 * NJ, 12 + 3 * NJ)
# Two runs of an episode are "apart" once any of these differ by more than this.
APART = {"base velocity (m/s)": (LIN, 0.1), "angular velocity (rad/s)": (ANG, 0.5),
         "gravity direction": (GRAV, 0.05), "joint position (rad)": (JPOS, 0.05)}


def make_env(a, gpu: bool, nudge: float) -> ArmatureNumpyEnv:
    env = ArmatureNumpyEnv(str(RB / "microduck/scene_walk.xml"), str(PARAMS[a.motor]), a.envs,
                           motor=a.motor, task=a.task, seed=a.seed)
    lib = env._lib
    lib.ae_disable_body_dr.argtypes = [ctypes.c_void_p]
    lib.ae_enable_gpu.argtypes = [ctypes.c_void_p]
    lib.ae_enable_gpu.restype = ctypes.c_uint8
    lib.ae_set_fixed_act_delay.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.ae_reseed.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_double]
    lib.ae_freeze_curriculum_at(env._h, 10**12)
    if not a.body_dr:
        lib.ae_disable_body_dr(env._h)
    lib.ae_set_fixed_act_delay(env._h, a.lag)
    if gpu and not lib.ae_enable_gpu(env._h):
        raise RuntimeError("GPU physics not available in this build")
    lib.ae_reseed(env._h, a.seed, nudge)
    return env


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test: chance of a split at least this lopsided between episodes
    that fall in one engine only, if neither engine makes falls more likely."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


class Episode:
    """First-episode bookkeeping for one engine."""

    def __init__(self, n: int):
        self.active = np.ones(n, bool)
        self.fell = np.zeros(n, bool)
        self.end = np.full(n, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--motor", default="hd1910", choices=["hd1910", "xl330"])
    add_task_arg(ap, walk_only=True, default="velocity")
    ap.add_argument("--lag", type=int, default=4, help="fixed command delay in substeps (training draws 3..6)")
    ap.add_argument("--nudge", type=float, default=1e-6, help="control: added to every env's first velocity (m/s)")
    ap.add_argument("--ticks", type=int, default=0, help="default: one full episode")
    ap.add_argument("--body-dr", action="store_true", help="keep body mass / inertia / CoM randomisation on")
    ap.add_argument("--list", type=int, default=10, help="episodes ending differently to list per pairing")
    ap.add_argument("--json", help="also write the result here")
    ap.add_argument("--alpha", type=float, default=0.01, help="fail when the fall split's p-value is below this")
    a = ap.parse_args()

    policy = Policy(a.ckpt)
    names = ["cpu", "cpu_nudged", "gpu"]
    envs = {"cpu": make_env(a, False, 0.0), "cpu_nudged": make_env(a, False, a.nudge),
            "gpu": make_env(a, True, 0.0)}
    n = a.envs
    ticks = a.ticks or envs["cpu"].max_episode_length
    ep = {k: Episode(n) for k in names}
    pairs = {"control": "cpu_nudged", "test": "gpu"}
    apart = {p: np.full(n, -1) for p in pairs}   # first tick the two runs are apart
    why = {p: np.full(n, "", dtype=object) for p in pairs}
    broken = {p: 0 for p in pairs}               # env-ticks where commands differed while together
    t0 = time.time()
    for t in range(ticks):
        crit = {k: envs[k].critic.copy() for k in names}
        for p, other in pairs.items():
            both = ep["cpu"].active & ep[other].active & (apart[p] < 0)
            d_cmd = np.abs(crit["cpu"][:, CMD] - crit[other][:, CMD]).max(axis=1)
            broken[p] += int((both & (d_cmd > 1e-6)).sum())
            for label, (sl, tol) in APART.items():
                d = np.abs(crit["cpu"][:, sl] - crit[other][:, sl]).max(axis=1)
                hit = both & (d > tol) & (apart[p] < 0)
                apart[p][hit] = t
                why[p][hit] = label
        for k in names:
            e = envs[k]
            e.step(policy(e.obs))
            done = (e.done != 0) & ep[k].active
            ep[k].fell[done & (e.timeout == 0)] = True
            ep[k].end[done] = t + 1
            ep[k].active &= ~done
        if not any(ep[k].active.any() for k in names):
            break
    wall = time.time() - t0
    for k in names:
        ep[k].end[ep[k].active] = ticks
        envs[k].close()

    dt = 0.02
    res = {"ckpt": a.ckpt, "envs": n, "seed": a.seed, "motor": a.motor, "lag": a.lag, "nudge": a.nudge,
           "body_dr": a.body_dr, "ticks": ticks, "wall_s": round(wall, 1),
           "falls": {k: int(ep[k].fell.sum()) for k in names}, "pairs": {}}
    for p, other in pairs.items():
        r, o = ep["cpu"].fell, ep[other].fell
        only_ref, only_other = np.flatnonzero(r & ~o), np.flatnonzero(~r & o)
        sec = np.where(apart[p] >= 0, apart[p] * dt, np.inf)
        together_end = np.minimum(ep["cpu"].end, ep[other].end) * dt
        # Episodes still running together at 5 / 10 s (of those that lasted that long in both).
        stay = {}
        for s in (2, 5, 10):
            alive = together_end >= s
            stay[f"{s}s"] = round(float((sec[alive] >= s).mean()), 3) if alive.any() else None
        lst = []
        for i in list(only_ref[: a.list]) + list(only_other[: a.list]):
            lst.append({"env": int(i), "fell_in": "cpu" if r[i] else other,
                        "fall_s": round(float((ep["cpu"].end[i] if r[i] else ep[other].end[i]) * dt), 2),
                        "apart_s": None if apart[p][i] < 0 else round(float(apart[p][i] * dt), 2),
                        "first_apart": why[p][i] or None})
        res["pairs"][p] = {
            "vs": other,
            "falls_both": int((r & o).sum()), "falls_cpu_only": int(len(only_ref)),
            f"falls_{other}_only": int(len(only_other)),
            "same_outcome": round(float((r == o).mean()), 4),
            "mcnemar_p": mcnemar_p(len(only_ref), len(only_other)),
            "still_together": stay,
            "median_apart_s": None if not np.isfinite(sec).any() else round(float(np.median(sec[np.isfinite(sec)])), 2),
            "never_apart": int((apart[p] < 0).sum()),
            "pairing_broken_env_ticks": broken[p],
            "differing_episodes": lst,
        }

    print(f"\n{n} envs, first episode each ({ticks * dt:.0f} s at most), {a.motor}, fixed delay {a.lag} substeps, seed {a.seed}")
    print("falls: " + ", ".join(f"{k} {v}" for k, v in res["falls"].items()))
    for p, q in res["pairs"].items():
        other = q["vs"]
        print(f"\n{p}: cpu vs {other}")
        print(f"  same outcome {q['same_outcome']:.1%}; falls in both {q['falls_both']}, cpu only {q['falls_cpu_only']}, "
              f"{other} only {q[f'falls_{other}_only']} (split p = {q['mcnemar_p']:.2g})")
        print(f"  runs still together: " + ", ".join(f"after {s} {v:.1%}" for s, v in q["still_together"].items() if v is not None)
              + f"; never apart {q['never_apart']}")
        if q["pairing_broken_env_ticks"]:
            print(f"  WARNING: commands differed on {q['pairing_broken_env_ticks']} env-ticks before the runs came apart: pairing broken")
        for d in q["differing_episodes"]:
            print(f"    env {d['env']}: fell in {d['fell_in']} at {d['fall_s']} s; apart at {d['apart_s']} s ({d['first_apart']})")
    # Verdict. Walking is chaotic, so episodes end differently even between two CPU runs; the
    # share with the same outcome hardly moves when the physics is wrong. What does move is the
    # split of one-engine-only falls: about even when the physics agrees, lopsided when one
    # engine makes falls more likely (McNemar's test for paired outcomes).
    t, c = res["pairs"]["test"], res["pairs"]["control"]
    ok = t["mcnemar_p"] >= a.alpha and not t["pairing_broken_env_ticks"]
    res["verdict"] = "PASS" if ok else "FAIL"
    print(f"\n{res['verdict']}: falls in one engine only split {t['falls_cpu_only']} (cpu) / "
          f"{t['falls_gpu_only']} (gpu), p = {t['mcnemar_p']:.2g} (fail below {a.alpha}); "
          f"control {c['falls_cpu_only']} / {c['falls_cpu_nudged_only']}, p = {c['mcnemar_p']:.2g}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "pairs"}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
