"""Evaluate one checkpoint for the Training Studio: metrics JSON plus an MP4 replay.

  uv run --frozen python ../../../../python/studio_eval.py --task standup --motor hd1910 \
      --checkpoint model_N.pt --output-dir DIR [--replica]

Metrics come from our Rust sim (and the replica's mjlab sim with --replica):
  walking   eval_policy.py: falls per robot-minute, velocity / yaw errors, forward-speed ratio
  stand-up  eval_standup.py: per start pose success, time to stand, final height and tilt
The replay runs one robot in the Rust sim and renders it with MuJoCo (same model file):
  walking   10 s with the env's own commands
  stand-up  3 s from each start pose (face down, face up, sitting, standing)
Writes DIR/replay.mp4 and DIR/evaluation.json, and prints the JSON.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armature_gym import ArmatureVecEnv  # noqa: E402
from eval_policy import load_policy  # noqa: E402
from train import PARAMS, SCENES  # noqa: E402

FPS = 50
POSES = {"face_down": (1, 0, 0, 0), "face_up": (0, 1, 0, 0), "sitting": (0, 0, 1, 0), "standing": (0, 0, 0, 1)}


def metrics(task, motor, ckpt, envs, replica):
    if task.startswith("standup"):
        import eval_standup as ev

        out = {"rust_env": ev.eval_rust(ckpt, envs, motor)}
        if replica:
            out["replica_env"] = ev.eval_replica(ckpt, envs, motor)
        rust = out["rust_env"]
        n = sum(1 for k in rust if k in POSES)
        successes = int(round(sum(rust[k]["success"] for k in POSES) * envs))
        out.update(kind="armature-standup", trials=n * envs, successes=successes,
                   success_rate=successes / max(n * envs, 1),
                   per_pose={k: {"success": rust[k]["success"], "t_up_s": rust[k]["t_up_s"],
                                 "z_end": rust[k]["z_end"], "tilt_end": rust[k]["tilt_end"]} for k in POSES},
                   note="One 6 s episode per start pose per robot, curriculum at its final stage. Simulation only.")
    else:
        import eval_policy as ev

        out = {"rust_env": ev.eval_rust(ckpt, envs, 1000, motor)}
        if replica:
            out["replica_env"] = ev.eval_replica(ckpt, envs, 500, motor)
        out.update(kind="armature-velocity",
                   note="Velocity tracking with the env's own commands, 20 s per robot. Simulation only.")
    return out


def replay(task, motor, ckpt, path, width, height, seconds):
    import imageio.v2 as imageio
    import mujoco

    scene = str(SCENES[task])
    env = ArmatureVecEnv(scene, str(PARAMS[motor]), 1, motor=motor, task=task, num_threads=1, seed=7)
    policy = load_policy(ckpt, env)
    m = mujoco.MjModel.from_xml_path(scene)
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height, width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 0.75, 135.0, -15.0
    writer = imageio.get_writer(path, fps=FPS, codec="libx264", quality=7, macro_block_size=8)
    frames = 0

    def shoot():
        nonlocal frames
        d.qpos[:] = env.qpos(0)
        mujoco.mj_forward(m, d)
        cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.06]
        renderer.update_scene(d, camera=cam)
        writer.append_data(renderer.render())
        frames += 1

    with torch.inference_mode():
        if task.startswith("standup"):
            env.freeze_curriculum_at(4000 * 24 + 1)
            for mix in POSES.values():
                env.set_ground_mix(mix)
                obs, _ = env.reset()
                shoot()
                for _ in range(int(3 * FPS)):
                    obs, *_ = env.step(policy(obs))
                    shoot()
        else:
            obs, _ = env.reset()
            shoot()
            for _ in range(int(seconds * FPS)):
                obs, *_ = env.step(policy(obs))
                shoot()
    writer.close()
    env.close()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["velocity", "velocity-real", "standup", "standup-roll", "standup-roll2", "standup-smooth"])
    ap.add_argument("--motor", required=True, choices=["hd1910", "xl330"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--replica", action="store_true", help="also score in the replica's mjlab sim (slower)")
    ap.add_argument("--seconds", type=float, default=10.0, help="walking replay length")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    t = time.time()
    summary = metrics(a.task, a.motor, a.checkpoint, a.envs, a.replica)
    print(json.dumps({"metrics_s": round(time.time() - t, 1)}), flush=True)
    t = time.time()
    frames = replay(a.task, a.motor, a.checkpoint, str(a.output_dir / "replay.mp4"), a.width, a.height, a.seconds)
    summary.update(task=a.task, motor=a.motor, checkpoint=Path(a.checkpoint).name, demo=False,
                   replay={"file": "replay.mp4", "frames": frames, "fps": FPS, "render_s": round(time.time() - t, 1),
                           "sim": "armature-sim Rust env, rendered with MuJoCo"})
    (a.output_dir / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
