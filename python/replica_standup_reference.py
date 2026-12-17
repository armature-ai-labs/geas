"""Stand-up parity reference: the replica's own mjlab StandUp-Flat env, random actions.

Same protocol as `armature-b2 --task standup` (curriculum held at stage 0, actions U(-0.2, 0.2)).
--motor xl330 is the replica's registered task; --motor hd1910 swaps the actuator exactly like the
replica's microduck_hd1910_env_cfg.py does for walking.

Run from third_party/microduck-replica/software/training with its uv env:
  uv run --frozen python <this file> --motor hd1910 --envs 64 --ticks 600
Prints one JSON line: steps/s, reward per step, episode length, per-term means, obs dims.
"""
import argparse
import json
import time
import sys
from pathlib import Path

import torch
import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replica_standup_cfg import make_cfg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--motor", default="hd1910", choices=["hd1910", "xl330"])
ap.add_argument("--envs", type=int, default=64)
ap.add_argument("--ticks", type=int, default=600)
ap.add_argument("--device", default="cpu")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--mode", default="mix", choices=["mix", "face_down", "face_up", "sitting", "standing"])
a = ap.parse_args()
torch.manual_seed(a.seed)

cfg = make_cfg(a.motor)
cfg.scene.num_envs = a.envs
cfg.seed = a.seed
# Curriculum off = stage-0 values. The push curriculum's stage 0 is "no push", so match it.
cfg.curriculum = {}
cfg.events["push_robot"].params["velocity_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0)}
MODES = {"face_down": (1, 0, 0, 0), "face_up": (0, 1, 0, 0), "sitting": (0, 0, 1, 0), "standing": (0, 0, 0, 1)}
if a.mode != "mix":
    keys = ("face_down_prob", "face_up_prob", "sitting_prob", "standing_prob")
    cfg.events["set_ground_state"].params.update(dict(zip(keys, map(float, MODES[a.mode]))))

env = ManagerBasedRlEnv(cfg=cfg, device=a.device)
obs, _ = env.reset()
nA = env.action_manager.total_action_dim
rs, eps, terms = 0.0, 0, {}
robot = env.scene["robot"]
zsum = tsum = 0.0
t = time.time()
for _ in range(a.ticks):
    act = torch.rand(env.num_envs, nA, device=a.device) * 0.4 - 0.2
    obs, rew, term, trunc, info = env.step(act)
    rs += rew.sum().item()
    q = robot.data.root_link_quat_w
    zsum += robot.data.root_link_pos_w[:, 2].sum().item()
    tsum += torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1))).sum().item()
    eps += int(term.sum().item() + trunc.sum().item())
    sr = env.reward_manager._step_reward
    for j, k in enumerate(env.reward_manager.active_terms):
        terms[k] = terms.get(k, 0.0) + sr[:, j].sum().item()
dt = time.time() - t
n = a.ticks * env.num_envs
print(json.dumps({
    "bench": "standup-parity", "backend": f"replica-mjlab-warp-{a.device}", "motor": a.motor, "mode": a.mode, "envs": env.num_envs,
    "mean_z": zsum / (a.ticks * env.num_envs), "mean_tilt_deg": tsum / (a.ticks * env.num_envs),
    "env_steps_per_s": n / dt, "mean_reward_per_step": rs / n, "episodes": eps,
    "mean_episode_len_ticks": n / max(eps, 1), "obs_dim": obs["actor"].shape[1], "critic_dim": obs["critic"].shape[1],
    "terms_per_step": {k: v / n for k, v in terms.items()},
}))
