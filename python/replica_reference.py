"""B2 reference: the replica's own mjlab env (MuJoCo Warp on CPU), random actions, same as armature-b2.

Run from third_party/microduck-replica/software/training with its uv env:
  uv run --frozen python <this file> --envs 64 --ticks 300
Prints one JSON line: env steps/s, reward per step, episode length, per-term means.
"""
import argparse, json, time

import torch
import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import make_microduck_hd1910_velocity_env_cfg

ap = argparse.ArgumentParser()
ap.add_argument("--envs", type=int, default=64)
ap.add_argument("--ticks", type=int, default=300)
ap.add_argument("--device", default="cpu")
a = ap.parse_args()
torch.manual_seed(0)
cfg = make_microduck_hd1910_velocity_env_cfg()
cfg.scene.num_envs = a.envs
cfg.curriculum = {}
env = ManagerBasedRlEnv(cfg=cfg, device=a.device)
env.reset()
nA = env.action_manager.total_action_dim
for _ in range(20):  # warm-up: kernel compilation happens on the first steps
    env.step(torch.zeros(env.num_envs, nA, device=a.device))
rs, eps, terms = 0.0, 0, {}
t = time.time()
for _ in range(a.ticks):
    act = torch.rand(env.num_envs, nA, device=a.device) * 0.4 - 0.2
    obs, rew, term, trunc, info = env.step(act)
    rs += rew.sum().item()
    eps += int(term.sum().item() + trunc.sum().item())
    sr = env.reward_manager._step_reward
    for j, k in enumerate(env.reward_manager.active_terms):
        terms[k] = terms.get(k, 0.0) + sr[:, j].sum().item()
dt = time.time() - t
n = a.ticks * env.num_envs
print(json.dumps({
    "bench": "B2", "backend": f"replica-mjlab-warp-{a.device}", "envs": env.num_envs,
    "env_steps_per_s": n / dt, "mean_reward_per_step": rs / n, "episodes": eps,
    "mean_episode_len_ticks": n / max(eps, 1), "obs_dim": obs["actor"].shape[1],
    "terms_per_step": {k: v / n for k, v in terms.items()},
}))
