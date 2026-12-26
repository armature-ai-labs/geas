"""Build a model package the Armature Duck 2.0 (microDuck, HD-1910 servos) accepts.

  python python/duck_package.py --onnx DIR/policy.onnx --task velocity --checkpoint model_3000.pt \
      --name "Geas HD-1910 walk" --out DIR/geas-walk-duck.zip

The duck's Studio (Models card, POST /api/models/import) takes a zip with policy.onnx,
manifest.json and deployment-contract.json at its root, plus optional deployment-runtime.json
and model-info.json. Its control program (robotd, Microduck-kissqy duck-control) re-checks the
contract before a policy enters the 50 Hz loop. This writes a generic "hd1910-v1" contract:

  input  obs[1,61]: gyro 3, projected gravity 3, joint pos - home 14, joint vel 14, last action 14,
                    twist 3, head command 4, body command 6 (x, y, z, roll, pitch, yaw)
  output actions[1,14]: joint target = home + 1.0 * action, no action EMA, normaliser inside ONNX
  joints: robotd order (left leg, neck and head, right leg), home pose and BAM file identical to
          the replica task geas-core reproduces (Mjlab-*-MicroDuck-HD1910 @ microduck-replica 034bb0c)

Every check Studio's importer makes is repeated here before the zip is written. With
GEAS_DUCK_VALIDATOR pointing at a build of the duck's own contract parser (see docs/duck-deploy.md),
that runs too.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOINTS = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
          "neck_pitch", "head_pitch", "head_yaw", "head_roll", "right_hip_yaw",
          "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")
HOME = (0.0, -0.0873, -0.4579, -0.0049, 0.4530, 0.3491, 0.3491, 0.0, 0.0, 0.0, 0.0873, 0.4579, 0.0049, -0.4530)
BAM_SHA256 = "ef2d51adfb1cc0831b9b02ca19aa9176fceecdf725148d084378d7d9a64afceb"  # hd1910/1910_m6.json
KP_FW = 5.0  # geas-core BamCfg for the Feetech HD-1910 (STS3215 controller)
DEG = 3.141592653589793 / 180.0

# Task names follow the replica; robotd picks the slot from the prefix (Mjlab-Velocity- -> walk,
# Mjlab-StandUp- -> stand). Ranges: "base" is the task config, "final" the last curriculum stage.
HEAD_BASE = [[-0.05, 0.05], [-0.05, 0.05], [-0.07, 0.07], [-0.015, 0.015]]
HEAD_FINAL = [[-1.1, 1.1], [-1.1, 1.1], [-1.4, 1.4], [-0.31, 0.31]]
XY, A0 = [-0.005, 0.005], [-0.05, 0.05]
TASKS = {
    "velocity": {"task": "Mjlab-Velocity-Flat-MicroDuck-HD1910", "slot": "walk",
                 "twist": {"lin_vel_x": [-0.4, 0.4], "lin_vel_y": [-0.3, 0.3], "ang_vel_z": [-1.0, 1.0]},
                 "body_base": [XY, XY, [-0.005, 0.005], A0, A0, A0],
                 "body_final": [XY, XY, [-0.005, 0.005], A0, A0, A0]},
    "standup": {"task": "Mjlab-StandUp-Flat-MicroDuck-HD1910", "slot": "stand",
                "twist": {"lin_vel_x": [-0.01, 0.01], "lin_vel_y": [-0.01, 0.01], "ang_vel_z": [-0.05, 0.05]},
                "body_base": [XY, XY, [-0.005, 0.005], A0, A0, A0],
                "body_final": [XY, XY, [-0.04, 0.03], [-15 * DEG, 15 * DEG], [-15 * DEG, 15 * DEG], A0]},
}
TASKS["velocity-real"] = TASKS["velocity"]
for _variant in ("standup-roll", "standup-roll2", "standup-smooth"):
    TASKS[_variant] = TASKS["standup"]


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build(onnx: Path, task_key: str, checkpoint: str, name: str):
    spec = TASKS[task_key]
    data = onnx.read_bytes()
    if onnx.with_name(onnx.name + ".data").exists():
        raise SystemExit(f"{onnx} keeps its weights in a side file; re-export with geas export")
    digest = hashlib.sha256(data).hexdigest()
    obs = lambda callable_, **params: {"func": {"callable": callable_}, "params": params,
                                        "clip": None, "scale": None, "history_length": 0}
    contract = {
        "schema": "microduck-deployment-contract/v1",
        "task": spec["task"],
        "task_adapter": "hd1910-v1",
        "slot": spec["slot"],
        "input_dim": 61,
        "output_dim": 14,
        "obs_normalizer": "baked_in_onnx",
        "control_hz": 50.0,
        "action_ema_old_weight": 0.0,
        "inference_action_scale": {
            "value": 1.0, "stage": "after_policy_before_environment_action_mapping", "baked_into_onnx": False,
            "formula": "q_target = home + training_action_scale * (inference_scale * policy_output)",
            "robot_applied": False},
        "model": {
            "joints": [{"name": n, "home_rad": h} for n, h in zip(JOINTS, HOME)],
            "actuators": [{"kp_fw": KP_FW, "parameter_file": {"name": "hd1910_m6.json", "sha256": BAM_SHA256}}],
        },
        "onnx_metadata": {
            "joint_names": ",".join(JOINTS),
            "default_joint_pos": ",".join(f"{h:.3f}" for h in HOME),
            "observation_names": "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command,head_command,body_command",
            "command_names": "twist,head_pose,body_pose",
            "action_scale": "1.0",
        },
        "actions": {"joint_pos": {"scale": 1.0, "offset": 0.0, "clip": None, "use_default_offset": True}},
        "observations": {"terms": {
            "base_ang_vel": obs("mjlab.envs.mdp.observations.base_ang_vel"),
            "projected_gravity": obs("mjlab.envs.mdp.observations.projected_gravity"),
            "joint_pos": obs("mjlab.envs.mdp.observations.joint_pos_rel"),
            "joint_vel": obs("mjlab.envs.mdp.observations.joint_vel_rel"),
            "actions": obs("mjlab.envs.mdp.observations.last_action"),
            "command": obs("mjlab.envs.mdp.observations.generated_commands", command_name="twist"),
            "head_command": obs("mjlab.envs.mdp.observations.generated_commands", command_name="head_pose"),
            "body_command": obs("mjlab.envs.mdp.observations.generated_commands", command_name="body_pose"),
        }},
        "commands": {"twist": {"ranges": spec["twist"]},
                     "head_pose": {"ranges": HEAD_BASE},
                     "body_pose": {"ranges": spec["body_base"]}},
        "deployment_verified": False,
        "producer": {"name": "geas", "workspace_commit": git_commit(), "geas_task": task_key, "checkpoint": checkpoint},
        "note": "Trained in Geas (geas-core Rust env + MLX or rsl_rl PPO). Not yet verified on hardware.",
    }
    manifest = {"name": name, "task": spec["task"], "onnx_sha256": digest, "checkpoint": checkpoint,
                "source_revision": git_commit(), "deployment_verified": False, "producer": "geas",
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    runtime = {"schema": "microduck-runtime-commands/v1", "model_sha256": digest,
               "commands": {"head_pose": HEAD_FINAL, "body_pose": spec["body_final"]}}
    info = {"name": name, "slot": spec["slot"], "producer": "geas"}
    return data, {"manifest.json": manifest, "deployment-contract.json": contract,
                  "deployment-runtime.json": runtime, "model-info.json": info}


def studio_checks(digest: str, files: dict):
    """The duck Studio importer's checks (studio/model_package.py, Armature Studio v2.1)."""
    c, m = files["deployment-contract.json"], files["manifest.json"]
    assert m["onnx_sha256"] == digest and m["task"] == c["task"], "manifest does not match the model"
    assert c["schema"] == "microduck-deployment-contract/v1" and c["task_adapter"] in ("hd1910-v1", "hd1910-v2", "hd1910-official0151")
    assert c["input_dim"] == 61 and c["output_dim"] == 14 and c["obs_normalizer"] == "baked_in_onnx"
    homes = {j["name"]: j["home_rad"] for j in c["model"]["joints"]}
    assert all(n in homes for n in JOINTS), "joint home missing"
    assert c["onnx_metadata"]["joint_names"] == ",".join(JOINTS), "joint order"
    a = c["model"]["actuators"]
    assert len(a) == 1 and a[0]["parameter_file"]["sha256"] == BAM_SHA256 and 1 <= a[0]["kp_fw"] <= 32
    assert isinstance(c["actions"]["joint_pos"], dict) and isinstance(c["observations"]["terms"], dict)
    r = files["deployment-runtime.json"]
    assert r["schema"] == "microduck-runtime-commands/v1" and r["model_sha256"] == digest


def onnx_check(data: bytes):
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        print("note: onnxruntime not installed here, skipped the ONNX shape check")
        return
    s = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    (i,), outs = s.get_inputs(), [o.name for o in s.get_outputs()]
    assert i.name == "obs" and list(i.shape) == [1, 61], f"input {i.name} {i.shape}"
    assert "actions" in outs, f"outputs {outs}"
    y = s.run(["actions"], {"obs": np.zeros((1, 61), np.float32)})[0]
    assert y.shape == (1, 14) and np.isfinite(y).all()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, type=Path)
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--motor", default="hd1910")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.motor != "hd1910":
        raise SystemExit("the Armature Duck 2.0 runs Feetech HD-1910 servos; this policy was trained for " + a.motor)
    name = a.name or f"Geas {TASKS[a.task]['slot']} {Path(a.checkpoint).stem}".strip()
    data, files = build(a.onnx, a.task, a.checkpoint, name)
    digest = hashlib.sha256(data).hexdigest()
    studio_checks(digest, files)
    onnx_check(data)
    validator = os.environ.get("GEAS_DUCK_VALIDATOR")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "policy.onnx").write_bytes(data)
        for fname, obj in files.items():
            (d / fname).write_text(json.dumps(obj, indent=2) + "\n")
        if validator:
            r = subprocess.run([validator, str(d / "policy.onnx")], capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit("duck contract parser rejected the package: " + (r.stderr or r.stdout).strip())
            print("duck contract parser: accepted")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
            for fname in ["policy.onnx", *files]:
                z.write(d / fname, fname)
    print(json.dumps({"package": str(a.out), "task": files["manifest.json"]["task"],
                      "slot": TASKS[a.task]["slot"], "onnx_sha256": digest, "name": name}))


if __name__ == "__main__":
    sys.exit(main())
