"""Rust-env side of the stand-up parity check: same protocol as replica_standup_reference.py
(curriculum at stage 0, no pushes, actions U(-0.2, 0.2), optional single start mode)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armature_gym import ArmatureVecEnv  # noqa: E402
from geas_task import scene  # noqa: E402
from train import PARAMS  # noqa: E402

MODES = {"face_down": (1, 0, 0, 0), "face_up": (0, 1, 0, 0), "sitting": (0, 0, 1, 0), "standing": (0, 0, 0, 1)}
ap = argparse.ArgumentParser()
ap.add_argument("--motor", default="hd1910", choices=["hd1910", "xl330"])
ap.add_argument("--mode", default="mix", choices=["mix", *MODES])
ap.add_argument("--envs", type=int, default=64)
ap.add_argument("--ticks", type=int, default=600)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed)
env = ArmatureVecEnv(str(scene("standup")), str(PARAMS[a.motor]), a.envs, motor=a.motor, task="standup", num_threads=a.threads, seed=a.seed + 7)
env.freeze_curriculum_at(0)
if a.mode != "mix":
    env.set_ground_mix(MODES[a.mode])
obs, _ = env.reset()
env.take_term_means()
rs, eps, zsum, tsum = 0.0, 0, 0.0, 0.0
t = time.time()
for _ in range(a.ticks):
    act = torch.rand(env.num_envs, env.num_actions) * 0.4 - 0.2
    obs, rew, done, ex = env.step(act)
    rs += rew.sum().item()
    eps += int(done.sum().item())
    zt = env.root_z_tilt()
    zsum += zt[:, 0].sum()
    tsum += zt[:, 1].sum()
dt = time.time() - t
n = a.ticks * env.num_envs
print(json.dumps({
    "bench": "standup-parity", "backend": "rust-env", "motor": a.motor, "mode": a.mode, "envs": env.num_envs,
    "mean_z": zsum / n, "mean_tilt_deg": tsum / n,
    "env_steps_per_s": n / dt, "mean_reward_per_step": rs / n, "episodes": eps, "mean_episode_len_ticks": n / max(eps, 1),
    "obs_dim": env.obs_dim, "critic_dim": env.critic_dim, "terms_per_step": env.take_term_means(),
}))
