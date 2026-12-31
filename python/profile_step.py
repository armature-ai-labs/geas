# SPDX-License-Identifier: Apache-2.0
"""Where one training step's time goes with Geas GPU physics and the MLX learner (as mlx_ppo.py's
collection loop does it). Random policy weights; 4,096 robots by default.

  .venv-mlx/bin/python python/profile_step.py [--envs 4096] [--steps 200]
"""

import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from armature_np import ArmatureNumpyEnv  # noqa: E402
from geas_task import scene  # noqa: E402
from mlx_ppo import PPO, PARAMS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--physics", default="gpu", choices=["gpu", "cpu"])
    a = ap.parse_args()
    env = ArmatureNumpyEnv(str(scene("velocity")), str(PARAMS["hd1910"]), a.envs, motor="hd1910", task="velocity", seed=1)
    if a.physics == "gpu":
        env.enable_gpu()
    ppo = PPO(env.obs_dim, env.critic_dim, env.num_actions)
    env.reset()
    env.set_episode_ticks(np.random.randint(0, env.max_episode_length, size=env.num_envs))  # as training
    parts = {k: [] for k in ("to_mlx", "act", "to_numpy", "env_step", "checks", "normalizer")}
    T = time.perf_counter
    for i in range(a.steps + 20):
        t0 = T()
        obs, cobs = mx.array(env.obs), mx.array(env.critic)
        mx.eval(obs, cobs)
        t1 = T()
        acts, vals, logp, mean, std = ppo.act(obs, cobs)
        mx.eval(acts, vals, logp, mean, std)
        t2 = T()
        act_np = np.array(acts, copy=False)
        _ = (np.array(vals, copy=False), np.array(logp, copy=False), np.array(mean, copy=False), np.array(std, copy=False))
        buf = env.obs.copy(), env.critic.copy()
        t3 = T()
        env.step(act_np)
        t4 = T()
        for arr in (env.obs, env.critic, env.rew):
            bad = ~np.isfinite(arr)
            if bad.any():
                arr[bad] = 0.0
        t5 = T()
        ppo.actor_norm.update(mx.array(env.obs))
        ppo.critic_norm.update(mx.array(env.critic))
        mx.eval(ppo._norm_state())
        t6 = T()
        if i >= 20:
            for k, v in zip(parts, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5)):
                parts[k].append(v * 1e3)
    tot = sum(np.median(v) for v in parts.values())
    print(f"{a.envs} robots, {a.physics} physics, median per step: total {tot:.1f} ms")
    for k, v in parts.items():
        print(f"  {k:11s} {np.median(v):6.2f} ms  ({100 * np.median(v) / tot:4.1f}%)")
    print(f"  x 24 steps = {24 * tot / 1e3:.3f} s collection per iteration")


if __name__ == "__main__":
    main()
