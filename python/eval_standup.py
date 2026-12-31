"""Evaluate a stand-up checkpoint in the Rust env AND in the replica's own mjlab env.

Curriculum frozen at its final stage (iteration 4000: full head and body command ranges, pushes
+-0.3 m/s). One synchronised 6 s episode per start mode, every env starting in that mode:
  face_down, face_up, sitting, standing
Per mode, from trunk height z and tilt (no noise):
  success     share of envs upright for the whole last second (z > 0.07 m, tilt < 30 deg)
  t_up_s      mean time to first reach upright standing (z > 0.09 m, tilt < 20 deg), envs that did
  z_end       mean trunk height over the last second
  tilt_end    mean tilt over the last second (deg)

  cd third_party/microduck-replica/software/training
  uv run --frozen python ../../../../python/eval_standup.py <model_N.pt> --motor hd1910 [--envs 64] [--which both]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armature_gym import ArmatureVecEnv  # noqa: E402
from eval_policy import load_policy  # noqa: E402
from geas_task import scene  # noqa: E402
from train import PARAMS  # noqa: E402

MODES = {
    "face_down": (1.0, 0.0, 0.0, 0.0),
    "face_up": (0.0, 1.0, 0.0, 0.0),
    "sitting": (0.0, 0.0, 1.0, 0.0),
    "standing": (0.0, 0.0, 0.0, 1.0),
}
TICKS = 299  # stop one tick before the 300-tick time-out resets the envs
FINAL_STEP = 4000 * 24 + 1
DT = 0.02


def score(zt: np.ndarray) -> dict:
    """zt: (ticks, envs, 2) trunk z and tilt."""
    z, tilt = zt[..., 0], zt[..., 1]
    last = slice(TICKS - 50, TICKS)
    held = ((z[last] > 0.07) & (tilt[last] < 30.0)).all(axis=0)
    up = (z > 0.09) & (tilt < 20.0)
    reached = up.any(axis=0)
    first = np.where(reached, up.argmax(axis=0), -1)
    return {
        "success": float(held.mean()),
        "t_up_s": float((first[reached] + 1).mean() * DT) if reached.any() else None,
        "reached_upright": float(reached.mean()),
        "z_end": float(z[last].mean()),
        "tilt_end": float(tilt[last].mean()),
    }


def eval_rust(ckpt: str, envs: int, motor: str) -> dict:
    env = ArmatureVecEnv(str(scene("standup")), str(PARAMS[motor]), envs, motor=motor, task="standup", seed=321)
    policy = load_policy(ckpt, env)
    env.freeze_curriculum_at(FINAL_STEP)
    out = {}
    with torch.inference_mode():
        for mode, mix in MODES.items():
            env.set_ground_mix(mix)
            obs, _ = env.reset()
            zt = []
            for _ in range(TICKS):
                obs, *_ = env.step(policy(obs))
                zt.append(env.root_z_tilt())
            out[mode] = score(np.stack(zt))
    env.close()
    return out


def eval_replica(ckpt: str, envs: int, motor: str, device: str = "cpu") -> dict:
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from replica_standup_cfg import make_cfg

    cfg = make_cfg(motor)
    cfg.scene.num_envs = envs
    # Keep every curriculum except the reset mix, which we set per mode below.
    cfg.curriculum.pop("ground_state_mix", None)
    base = ManagerBasedRlEnv(cfg=cfg, device=device)
    env = RslRlVecEnvWrapper(base)
    policy = load_policy(ckpt, env)
    base.common_step_counter = FINAL_STEP
    robot = base.scene["robot"]
    ev = base.event_manager.get_term_cfg("set_ground_state")
    keys = ("face_down_prob", "face_up_prob", "sitting_prob", "standing_prob")
    out = {}
    with torch.inference_mode():
        for mode, mix in MODES.items():
            ev.params.update(dict(zip(keys, mix)))
            obs, _ = env.reset()
            zt = []
            for _ in range(TICKS):
                obs, *_ = env.step(policy(obs))
                q = robot.data.root_link_quat_w
                tilt = torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))
                z = robot.data.root_link_pos_w[:, 2] - base.scene.env_origins[:, 2]
                zt.append(torch.stack([z, tilt], dim=1).cpu().numpy())
            out[mode] = score(np.stack(zt))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--motor", default="hd1910", choices=["hd1910", "xl330"])
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--which", default="both", choices=["both", "rust", "replica"])
    ap.add_argument("--replica-device", default="cpu")
    a = ap.parse_args()
    res = {"ckpt": a.ckpt, "motor": a.motor}
    if a.which in ("both", "rust"):
        t = time.time()
        res["rust_env"] = eval_rust(a.ckpt, a.envs, a.motor)
        res["rust_env"]["wall_s"] = time.time() - t
        print(json.dumps({"rust_env": res["rust_env"]}), flush=True)
    if a.which in ("both", "replica"):
        t = time.time()
        res["replica_env"] = eval_replica(a.ckpt, a.envs, a.motor, a.replica_device)
        res["replica_env"]["wall_s"] = time.time() - t
        print(json.dumps({"replica_env": res["replica_env"]}), flush=True)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
