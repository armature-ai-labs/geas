"""Export a checkpoint's actor (observation normaliser included) to ONNX and check it.

  uv run --frozen python ../../../../python/export_onnx.py --task standup --motor hd1910 \
      --checkpoint model_N.pt --onnx-file DIR/policy.onnx

Contract: 61 float32 inputs -> 14 joint-position offsets from HOME (scale 1), 50 Hz, the same
observation layout as Pollen's microduck_rl and the replica. The export is checked against the
PyTorch policy on 256 random observations with onnxruntime.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armature_gym import ArmatureVecEnv  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from train import PARAMS, SCENES, train_cfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["velocity", "velocity-real", "standup", "standup-roll", "standup-roll2", "standup-smooth"])
    ap.add_argument("--motor", required=True, choices=["hd1910", "xl330"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--onnx-file", required=True, type=Path)
    a = ap.parse_args()
    env = ArmatureVecEnv(str(SCENES[a.task]), str(PARAMS[a.motor]), 1, motor=a.motor, task=a.task, num_threads=1)
    runner = OnPolicyRunner(env, train_cfg(0, 10**9), log_dir=None, device="cpu")
    runner.load(a.checkpoint, map_location="cpu")
    a.onnx_file.parent.mkdir(parents=True, exist_ok=True)
    runner.export_policy_to_onnx(str(a.onnx_file.parent), a.onnx_file.name)
    # torch.onnx may write the weights to a side file (<name>.data). Robots and the duck's model
    # import take one file, so fold the weights back in (the policy is under 1 MB) and drop the side file.
    import onnx

    side = a.onnx_file.parent / (a.onnx_file.name + ".data")
    model = onnx.load(str(a.onnx_file), load_external_data=True)
    onnx.save_model(model, str(a.onnx_file), save_as_external_data=False)
    if side.exists():
        side.unlink()
    policy = runner.get_inference_policy(device="cpu")

    import onnxruntime as ort

    sess = ort.InferenceSession(str(a.onnx_file), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    x = np.random.default_rng(0).normal(size=(256, env.obs_dim)).astype(np.float32)
    onnx_out = np.concatenate([sess.run(None, {inp.name: x[i:i + 1]})[0] for i in range(len(x))])
    with torch.inference_mode():
        torch_out = policy({"actor": torch.from_numpy(x)} if not isinstance(policy, torch.jit.ScriptModule) else torch.from_numpy(x))
        torch_out = torch_out.numpy() if hasattr(torch_out, "numpy") else np.asarray(torch_out)
    err = float(np.abs(onnx_out - torch_out).max())
    meta = {"task": a.task, "motor": a.motor, "checkpoint": Path(a.checkpoint).name, "obs_dim": env.obs_dim,
            "action_dim": int(onnx_out.shape[1]), "control_hz": 50, "action": "joint position offset from HOME, scale 1",
            "input_name": inp.name, "input_shape": inp.shape, "max_abs_diff_vs_torch": err,
            "obs_normaliser": "inside the ONNX graph (rsl_rl MLPModel.as_onnx)"}
    (a.onnx_file.parent / "policy.json").write_text(json.dumps(meta, indent=2))
    env.close()
    print(json.dumps(meta), flush=True)
    if err > 1e-4:
        raise SystemExit(f"ONNX output differs from PyTorch by {err}")


if __name__ == "__main__":
    main()
