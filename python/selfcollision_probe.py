"""How often does walking touch robot parts to each other (mesh vs mesh self collision)?

  .venv/bin/python python/selfcollision_probe.py --checkpoint runs/.../model_3000.pt [--envs 64] [--seconds 20]

Runs a walking policy in our Rust env (geas-core, MuJoCo C), copies each robot's pose into a
MuJoCo model of the same scene every control tick (50 Hz) and lists its contacts by pair:
foot vs floor (supported by the Geas GPU engine) and robot part vs robot part (not supported yet).
Prints the share of robot-ticks with any self contact, per pair, and the deepest penetration.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armature_gym import ArmatureVecEnv  # noqa: E402
from eval_policy import load_policy  # noqa: E402
from geas_task import scene  # noqa: E402
from train import PARAMS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task", default="velocity")
    ap.add_argument("--motor", default="hd1910")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=20.0)
    a = ap.parse_args()

    xml = str(scene(a.task))
    env = ArmatureVecEnv(scene, str(PARAMS[a.motor]), a.envs, motor=a.motor, task=a.task, num_threads=8, seed=11)
    policy = load_policy(a.checkpoint, env)
    m = mujoco.MjModel.from_xml_path(scene)
    d = mujoco.MjData(m)
    name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}({mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])})"

    ticks = int(a.seconds * 50)
    self_ticks = 0
    pairs = Counter()
    deepest = 0.0
    floor_contacts = 0
    obs, _ = env.reset()
    with torch.inference_mode():
        for _ in range(ticks):
            obs, *_ = env.step(policy(obs))
            for i in range(a.envs):
                d.qpos[:] = env.qpos(i)
                mujoco.mj_kinematics(m, d)
                mujoco.mj_collision(m, d)
                hit = False
                for c in d.contact[: d.ncon]:
                    if m.geom_bodyid[c.geom1] == 0 or m.geom_bodyid[c.geom2] == 0:
                        floor_contacts += 1
                        continue
                    if c.dist >= 0:
                        continue
                    hit = True
                    pairs[(name(c.geom1), name(c.geom2))] += 1
                    deepest = min(deepest, c.dist)
                self_ticks += hit
    env.close()
    n = ticks * a.envs
    print(f"{a.envs} robots x {a.seconds:.0f} s ({n} robot-ticks at 50 Hz), checkpoint {a.checkpoint}")
    print(f"robot-ticks with any self contact: {self_ticks} ({100 * self_ticks / n:.2f}%)")
    print(f"foot-floor contacts per robot-tick: {floor_contacts / n:.2f}")
    for (g1, g2), k in pairs.most_common():
        print(f"  {g1} vs {g2}: {k} contacts")
    print(f"deepest self penetration: {deepest * 1000:.2f} mm")


if __name__ == "__main__":
    main()
