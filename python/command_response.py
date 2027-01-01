"""How well does a walking policy do what it is told, and does it stay inside the real joint limits?

One command at a time (turn on the spot, turn while walking, forward, sideways), held for the whole run, many robots per command.
Prints the speed it really reached for each (and "stuck": the share of robots that reached less than a
fifth of it, because an average hides robots that just stand there), then for every joint how often the policy's target or
the joint itself is outside the robot profile's limits (crates/geas-robot/robots/microduck). The
real duck holds targets inside those limits.

CPU MuJoCo, end-of-curriculum randomisation, sensor noise and pushes on. The first 2 s are left out.

  .venv-mlx/bin/python python/command_response.py runs/<run>/model_1500.npz [more.npz ...] [--json out.json]
"""

import argparse
import ctypes
import json
import tomllib

import numpy as np

from geas_task import add_task_arg, task_info
from gpu_replay import ANG, CMD, LIN, NJ, ROOT, Policy, make_env

NEAR = np.radians(3)  # this close to a limit counts as leaning on the stop
GRID = {
    "turn": [-1.0, -0.8, -0.5, -0.25, 0.25, 0.5, 0.8, 1.0],         # on the spot
    "walk+turn": [-0.8, -0.5, -0.25, 0.25, 0.5, 0.8],              # while walking at 0.2 m/s
    "forward": [-0.4, -0.2, 0.1, 0.2, 0.3, 0.4],
    "sideways": [-0.3, -0.15, 0.15, 0.3],
}
AXIS = {"forward": 0, "sideways": 1, "turn": 2, "walk+turn": 2}
JOINTS = tomllib.loads((ROOT / "crates/geas-robot/robots/microduck/robot.toml").read_text())["joint"]


def measure(ckpt: str, a) -> dict:
    cmds = [("still", 0.0)] + [(k, v) for k, vs in GRID.items() for v in vs]
    n = len(cmds) * a.per
    env = make_env(n, a.motor, a.seed, gpu=False, body_dr=True, task=a.task)
    policy = Policy(ckpt)
    want = np.zeros((n, 7))
    for i, (k, v) in enumerate(cmds):
        if k != "still":
            want[i * a.per:(i + 1) * a.per, AXIS[k]] = v
        if k == "walk+turn":
            want[i * a.per:(i + 1) * a.per, 0] = 0.2
    set_commands = env._lib.ae_set_commands
    set_commands.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    ptr = want.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    home = np.array(task_info(a.task)["home"])  # what this policy's actions and joint readings count from
    lo, hi = np.array([j["min"] for j in JOINTS]), np.array([j["max"] for j in JOINTS])
    got, count, age = np.zeros((n, 3)), np.zeros(n), np.zeros(n)
    falls = np.zeros(n)
    t_out, q_out, t_max, near = np.zeros(NJ), np.zeros(NJ), np.zeros(NJ), np.zeros(NJ)
    still, still_n = np.zeros((a.per, NJ)), np.zeros(a.per)  # joint angles of the robots asked to stand still
    set_commands(env._h, ptr)
    env.step(np.zeros((n, NJ), np.float32))  # the observations now carry the commands
    for _ in range(a.ticks):
        act = policy(env.obs)
        target = home + act
        env.step(act)
        fell = (env.done != 0) & (env.timeout == 0)
        falls += fell
        age = np.where(env.done != 0, 0, age + 1)
        set_commands(env._h, ptr)
        c = env.critic
        use = (age > 100) & (np.abs(c[:, CMD] - want[:, :3]).max(axis=1) < 1e-5)
        got[use] += np.stack([c[use, LIN][:, 0], c[use, LIN][:, 1], c[use, ANG][:, 2]], axis=1)
        count += use
        over = np.maximum(lo - target, target - hi)
        t_out += (over > 1e-3).sum(axis=0)
        t_max = np.maximum(t_max, over.max(axis=0))
        q = home + c[:, 9:9 + NJ]
        q_out += ((q < lo - 1e-3) | (q > hi + 1e-3)).sum(axis=0)
        near += ((q < lo + NEAR) | (q > hi - NEAR)).sum(axis=0)
        ok = age[:a.per] > 100
        still[ok] += q[:a.per][ok]
        still_n += ok
    env.close()
    mean = got / np.maximum(count, 1)[:, None]
    rows = []
    for i, (k, v) in enumerate(cmds):
        s = slice(i * a.per, (i + 1) * a.per)
        m = mean[s].mean(axis=0)
        stuck = float(np.mean(mean[s, AXIS[k]] / v < 0.2)) if k != "still" else 0.0
        rows.append({"command": k, "asked": v, "got": [round(float(x), 3) for x in m], "stuck_pct": round(100 * stuck),
                     "falls_per_min": round(float(falls[s].sum() / (a.per * a.ticks * 0.02 / 60)), 3)})
    total = n * a.ticks
    stand = still / np.maximum(still_n, 1)[:, None]
    limits = {j["name"]: {"target_outside_pct": round(100 * float(t_out[i]) / total, 3),
                          "target_past_by_deg": round(float(np.degrees(max(t_max[i], 0))), 1),
                          "joint_outside_pct": round(100 * float(q_out[i]) / total, 3),
                          "joint_near_stop_pct": round(100 * float(near[i]) / total, 3),
                          "standing_deg": round(float(np.degrees(stand[:, i].mean())), 1),
                          "standing_worst_deg": round(float(np.degrees(np.abs(stand[:, i]).max())), 1)} for i, j in enumerate(JOINTS)}
    ratio = {k: round(float(np.mean([r["got"][AXIS[k]] / r["asked"] for r in rows if r["command"] == k])), 3) for k in GRID}
    return {"ckpt": ckpt, "task": a.task, "ratio": ratio, "falls_per_min": round(float(falls.sum() / (total * 0.02 / 60)), 3),
            "commands": rows, "limits": limits}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--per", type=int, default=32, help="robots per command")
    ap.add_argument("--ticks", type=int, default=900, help="50 per second; an episode is 1000")
    ap.add_argument("--motor", default="hd1910", choices=["hd1910", "xl330"])
    add_task_arg(ap, walk_only=True, default="velocity-real",
                 help="velocity-real holds targets inside the real limits, like the real duck; velocity does not")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json")
    a = ap.parse_args()
    out = []
    for ck in a.ckpt:
        r = measure(ck, a)
        out.append(r)
        print(f"\n{ck}\n  share of the asked speed reached: " + ", ".join(f"{k} {v:.0%}" for k, v in r["ratio"].items())
              + f"; falls per minute {r['falls_per_min']}")
        for k in GRID:
            print(f"  {k:9}" + "  ".join(f"{x['asked']:+.2f}>{x['got'][AXIS[k]]:+.2f}" + (f" ({x['stuck_pct']}% stuck)" if x["stuck_pct"] >= 5 else "")
                                         for x in r["commands"] if x["command"] == k))
        bad = {k: v for k, v in r["limits"].items() if v["target_outside_pct"] or v["joint_outside_pct"]}
        for k, v in bad.items():
            print(f"  {k:16} target outside {v['target_outside_pct']:6.2f}% of the time (by up to {v['target_past_by_deg']:.0f} deg), joint outside {v['joint_outside_pct']:.2f}%")
        print("  standing still, hip yaw: " + ", ".join(f"{s} {r['limits'][s + '_hip_yaw']['standing_deg']:+.1f} deg (worst robot {r['limits'][s + '_hip_yaw']['standing_worst_deg']:.1f})" for s in ("left", "right")))
        close = {k: v["joint_near_stop_pct"] for k, v in r["limits"].items() if v["joint_near_stop_pct"] >= 0.05}
        print("  within 3 deg of a stop: " + (", ".join(f"{k} {v:.1f}%" for k, v in close.items()) or "never"))
        if a.json:
            with open(a.json, "w") as f:
                json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
