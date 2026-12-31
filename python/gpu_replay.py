"""Replay a trained walking policy in the Rust env on CPU MuJoCo and on Geas GPU physics.

Same env code, same seed, same metrics as eval_policy.py (from the noise-free critic obs):
  falls_per_env_min   terminations that are not time-outs, per env-minute
  lin_err             mean |cmd_xy - base_vel_xy| (m/s)
  yaw_err             mean |cmd_wz - base_wz| (rad/s)
  fwd_ratio           achieved / commanded forward speed, ticks with cmd_x > 0.2
  reward_per_tick     mean reward per tick
The curriculum is frozen at its final stage. Body mass / inertia / CoM randomisation is off in
both backends unless --body-dr.

  .venv-mlx/bin/python python/gpu_replay.py runs/<run>/model_3000.npz --envs 1024 --ticks 3000 --which both
"""

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np

from armature_np import ArmatureNumpyEnv
from geas_task import add_task_arg

ROOT = Path(__file__).resolve().parents[1]
RB = ROOT / "third_party/microduck-replica/software/training/src/mjlab_microduck/robot"
PARAMS = {"hd1910": RB / "hd1910/1910_m6.json", "xl330": ROOT / "params/xl330_m6.json"}
NJ = 14
LIN, ANG, CMD = slice(0, 3), slice(3, 6), slice(9 + 3 * NJ, 12 + 3 * NJ)


class Policy:
    """Deterministic actor (mean action) from an MLX model_N.npz: normaliser + ELU MLP."""

    def __init__(self, npz: str, eps: float = 1e-2):
        w = np.load(npz)
        self.mean = w["actor_norm.mean"].astype(np.float32)
        self.std = w["actor_norm.std"].astype(np.float32) + eps
        self.layers = []
        i = 0
        while f"actor.mlp.layers.{i}.weight" in w.files:
            self.layers.append((w[f"actor.mlp.layers.{i}.weight"].astype(np.float32), w[f"actor.mlp.layers.{i}.bias"].astype(np.float32)))
            i += 1

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = (obs - self.mean) / self.std
        for k, (W, b) in enumerate(self.layers):
            x = x @ W.T + b
            if k < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
        return x.astype(np.float32)


def make_env(envs: int, motor: str, seed: int, gpu: bool, body_dr: bool = False, task: str = "velocity") -> ArmatureNumpyEnv:
    env = ArmatureNumpyEnv(str(RB / "microduck/scene_walk.xml"), str(PARAMS[motor]), envs, motor=motor, task=task, seed=seed)
    lib = env._lib
    lib.ae_disable_body_dr.argtypes = [ctypes.c_void_p]
    lib.ae_enable_gpu.argtypes = [ctypes.c_void_p]
    lib.ae_enable_gpu.restype = ctypes.c_uint8
    lib.ae_freeze_curriculum_at(env._h, 10**12)
    if not body_dr:
        lib.ae_disable_body_dr(env._h)  # resets every env
    else:
        env.reset()  # so the first episodes also use the frozen curriculum's ranges
    if gpu and not lib.ae_enable_gpu(env._h):
        raise RuntimeError("GPU physics not available in this build")
    return env


def run(policy: Policy, env: ArmatureNumpyEnv, ticks: int) -> dict:
    n_env = env.num_envs
    falls = 0
    lin_err = yaw_err = rew_sum = fwd_cmd = fwd_act = 0.0
    t0 = time.time()
    for _ in range(ticks):
        critic = env.critic
        cmd, lin, ang = critic[:, CMD], critic[:, LIN], critic[:, ANG]
        lin_err += float(np.linalg.norm(cmd[:, :2] - lin[:, :2], axis=1).sum())
        yaw_err += float(np.abs(cmd[:, 2] - ang[:, 2]).sum())
        m = cmd[:, 0] > 0.2
        fwd_cmd += float(cmd[m, 0].sum())
        fwd_act += float(lin[m, 0].sum())
        env.step(policy(env.obs))
        rew_sum += float(env.rew.sum())
        falls += int(((env.done != 0) & (env.timeout == 0)).sum())
    n = n_env * ticks
    return {
        "falls_per_env_min": falls / (n * 0.02 / 60),
        "falls": falls,
        "lin_err": lin_err / n,
        "yaw_err": yaw_err / n,
        "fwd_ratio": fwd_act / fwd_cmd if fwd_cmd else float("nan"),
        "reward_per_tick": rew_sum / n,
        "wall_s": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--ticks", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=123)
    add_task_arg(ap, walk_only=True, default="velocity")
    ap.add_argument("--motor", default="hd1910", choices=["hd1910", "xl330"])
    ap.add_argument("--which", default="both", choices=["both", "cpu", "gpu"])
    ap.add_argument("--body-dr", action="store_true", help="keep body mass / inertia / CoM randomisation on")
    a = ap.parse_args()
    policy = Policy(a.ckpt)
    res = {"ckpt": a.ckpt, "envs": a.envs, "ticks": a.ticks, "seed": a.seed}
    for which in (["cpu", "gpu"] if a.which == "both" else [a.which]):
        env = make_env(a.envs, a.motor, a.seed, which == "gpu", a.body_dr, a.task)
        res[which] = run(policy, env, a.ticks)
        env.close()
        print(json.dumps({which: res[which]}), flush=True)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
