"""Evaluate a trained checkpoint in the Rust env AND in the replica's own mjlab env (B4 cross-check).

Both envs expose the same 61-dim actor obs and 76-dim critic obs layout, so the same policy runs
in both unchanged. Metrics, from the critic obs (no noise):
  falls_per_min   terminations that are not time-outs, per env-minute
  lin_err         mean |cmd_xy - base_vel_xy| (m/s)
  yaw_err         mean |cmd_wz - base_wz| (rad/s)
  fwd_ratio       achieved / commanded forward speed, ticks with cmd_x > 0.2
  reward          mean reward per tick

  cd third_party/microduck-replica/software/training
  uv run --frozen python ../../../../python/eval_policy.py <model_N.pt> [--envs 64] [--ticks 1000] [--which both]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armature_gym import ArmatureVecEnv  # noqa: E402
from train import PARAMS, RB, train_cfg  # noqa: E402

NJ = 14
LIN, ANG, CMD = slice(0, 3), slice(3, 6), slice(9 + 3 * NJ, 12 + 3 * NJ)


def load_policy(ckpt: str, env) -> torch.nn.Module:
    runner = OnPolicyRunner(env, train_cfg(0, 10**9), log_dir=None, device="cpu")
    runner.load(ckpt, map_location="cpu")
    return runner.get_inference_policy(device="cpu")


def run(policy, step_fn, obs, num_envs: int, ticks: int) -> dict:
    falls = 0
    lin_err = yaw_err = rew_sum = 0.0
    fwd_cmd = fwd_act = 0.0
    with torch.inference_mode():
        for _ in range(ticks):
            critic = obs["critic"]
            cmd, lin, ang = critic[:, CMD], critic[:, LIN], critic[:, ANG]
            lin_err += torch.linalg.norm(cmd[:, :2] - lin[:, :2], dim=1).sum().item()
            yaw_err += (cmd[:, 2] - ang[:, 2]).abs().sum().item()
            m = cmd[:, 0] > 0.2
            fwd_cmd += cmd[m, 0].sum().item()
            fwd_act += lin[m, 0].sum().item()
            actions = policy(obs)
            obs, rew, term, tout = step_fn(actions)
            rew_sum += rew.sum().item()
            falls += int((term & ~tout).sum().item())
    n = num_envs * ticks
    minutes = n * 0.02 / 60
    return {
        "falls_per_env_min": falls / minutes,
        "lin_err": lin_err / n,
        "yaw_err": yaw_err / n,
        "fwd_ratio": fwd_act / fwd_cmd if fwd_cmd else float("nan"),
        "reward_per_tick": rew_sum / n,
    }


def eval_rust(ckpt, envs, ticks, motor):
    env = ArmatureVecEnv(str(RB / "microduck/scene_walk.xml"), str(PARAMS[motor]), envs, motor=motor, seed=123)
    policy = load_policy(ckpt, env)
    obs, _ = env.reset()

    def step(a):
        o, r, d, ex = env.step(a)
        return o, r, d.bool(), ex["time_outs"]

    t = time.time()
    out = run(policy, step, obs, envs, ticks)
    out["wall_s"] = time.time() - t
    env.close()
    return out


def eval_replica(ckpt, envs, ticks, motor, device="cpu"):
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab_microduck.tasks.microduck_hd1910_env_cfg import make_microduck_hd1910_velocity_env_cfg
    from mjlab_microduck.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg

    cfg = make_microduck_hd1910_velocity_env_cfg() if motor == "hd1910" else make_microduck_velocity_env_cfg()
    cfg.scene.num_envs = envs
    cfg.curriculum = {}
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
    policy = load_policy(ckpt, env)
    obs = env.get_observations()

    def step(a):
        o, r, d, ex = env.step(a)
        tout = ex.get("time_outs", torch.zeros_like(d, dtype=torch.bool)).bool()
        return o, r, d.bool(), tout

    for _ in range(10):  # warm-up (kernel compilation)
        obs, *_ = step(policy(obs))
    t = time.time()
    out = run(policy, step, obs, envs, ticks)
    out["wall_s"] = time.time() - t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--ticks", type=int, default=1000)
    ap.add_argument("--replica-ticks", type=int, default=500)
    ap.add_argument("--which", default="both", choices=["both", "rust", "replica"])
    ap.add_argument("--motor", default="hd1910", choices=["hd1910", "xl330"])
    ap.add_argument("--replica-device", default="cpu")
    a = ap.parse_args()
    res = {"ckpt": a.ckpt, "motor": a.motor}
    if a.which in ("both", "rust"):
        res["rust_env"] = eval_rust(a.ckpt, a.envs, a.ticks, a.motor)
        print(json.dumps({"rust_env": res["rust_env"]}), flush=True)
    if a.which in ("both", "replica"):
        res["replica_env"] = eval_replica(a.ckpt, a.envs, a.replica_ticks, a.motor, a.replica_device)
        print(json.dumps({"replica_env": res["replica_env"]}), flush=True)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
