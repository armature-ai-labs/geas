"""Train a microDuck policy with rsl_rl PPO on the Rust env: walking (B3) or stand-up.

Hyperparameters are the replica's MicroduckHD1910RlCfg (microduck-replica @ 034bb0c, rsl_rl 5.0.1):
actor/critic MLP 512-256-128 ELU with obs normalisation, PPO lr 1e-3 adaptive (KL 0.01), 5 epochs,
4 minibatches, gamma 0.99, lambda 0.95, entropy 0.01, clip 0.2, 24 steps per env per iteration.

Run with the replica's uv env (it has torch, rsl_rl 5.0.1, tensordict):
  cd third_party/microduck-replica/software/training
  uv run --frozen python ../../../../python/train.py --envs 4096 --iters 3000 --device mps
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armature_gym import ROOT, ArmatureVecEnv  # noqa: E402

RB = ROOT / "third_party/microduck-replica/software/training/src/mjlab_microduck/robot"
PARAMS = {"hd1910": RB / "hd1910/1910_m6.json", "xl330": ROOT / "params/xl330_m6.json"}
# Walking uses the replica's walk model; stand-up needs the all-collisions model (scene.xml).
SCENES = {"velocity": RB / "microduck/scene_walk.xml", "velocity-real": RB / "microduck/scene_walk.xml", "standup": RB / "microduck/scene.xml",
          "standup-roll": RB / "microduck/scene.xml", "standup-roll2": RB / "microduck/scene.xml", "standup-smooth": RB / "microduck/scene.xml"}


def train_cfg(seed: int, save_interval: int, learning_rate: float = 1.0e-3) -> dict:
    mlp = {"hidden_dims": [512, 256, 128], "activation": "elu", "obs_normalization": True, "class_name": "MLPModel"}
    return {
        "seed": seed,
        "num_steps_per_env": 24,
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
        "save_interval": save_interval,
        "logger": "tensorboard",
        "class_name": "OnPolicyRunner",
        "actor": {**mlp, "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}},
        "critic": dict(mlp),
        "algorithm": {
            "num_learning_epochs": 5, "num_mini_batches": 4, "learning_rate": learning_rate, "schedule": "adaptive",
            "gamma": 0.99, "lam": 0.95, "entropy_coef": 0.01, "desired_kl": 0.01, "max_grad_norm": 1.0,
            "value_loss_coef": 1.0, "use_clipped_value_loss": True, "clip_param": 0.2,
            "normalize_advantage_per_mini_batch": False, "optimizer": "adam", "share_cnn_encoders": False,
            "class_name": "PPO",
        },
    }


class LoggingEnv(ArmatureVecEnv):
    """Adds episode stats and reward-term means to extras["log"] once per PPO iteration."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._n = 0

    def step(self, actions):
        obs, rew, done, extras = super().step(actions)
        self._n += 1
        if self._n % 24 == 0:
            count, mean_ret = self.take_episode_stats()
            log = {f"Reward_terms/{k}": torch.tensor(v) for k, v in self.take_term_means().items()}
            if count:
                log["Episode/mean_return_rust"] = torch.tensor(mean_ret)
            extras["log"] = log
        return obs, rew, done, extras


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--motor", default="hd1910", choices=["hd1910", "xl330"])
    ap.add_argument("--task", default="velocity", choices=["velocity", "velocity-real", "standup", "standup-roll", "standup-roll2", "standup-smooth"])
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0, help="env threads, 0 = all cores")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-interval", type=int, default=250)
    ap.add_argument("--lr", type=float, default=1.0e-3, help="PPO learning rate (adaptive schedule start)")
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--resume", default=None, help="checkpoint .pt to continue from")
    a = ap.parse_args()

    log_dir = a.log_dir or str(ROOT / "runs" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{a.task}_{a.motor}_{a.device}_{a.envs}")
    os.makedirs(log_dir, exist_ok=True)
    env = LoggingEnv(str(SCENES[a.task]), str(PARAMS[a.motor]), a.envs, motor=a.motor, task=a.task,
                     num_threads=a.threads, device=a.device, seed=a.seed)
    cfg = train_cfg(a.seed, a.save_interval, a.lr)
    with open(os.path.join(log_dir, "train_cfg.json"), "w") as f:
        json.dump({"args": vars(a), "train_cfg": cfg, "obs_dim": env.obs_dim, "critic_dim": env.critic_dim}, f, indent=1)
    runner = OnPolicyRunner(env, cfg, log_dir=log_dir, device=a.device)
    # Same line mjlab's train script prints; the Training Studio uses it to find checkpoints.
    print(f"Logging experiment in directory: {os.path.abspath(log_dir)}", flush=True)
    if a.resume:
        runner.load(a.resume)
    print(f"[armature] task={a.task} motor={a.motor} envs={a.envs} device={a.device} obs={env.obs_dim} critic={env.critic_dim} log_dir={log_dir}", flush=True)
    t0 = time.time()
    runner.learn(num_learning_iterations=a.iters, init_at_random_ep_len=True)
    runner.save(os.path.join(log_dir, f"model_{runner.current_learning_iteration}.pt"))
    print(f"[armature] done in {time.time() - t0:.0f} s", flush=True)
    env.close()


if __name__ == "__main__":
    main()
