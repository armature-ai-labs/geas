"""Convert an MLX checkpoint (mlx_ppo.py model_N.npz) into an rsl_rl .pt checkpoint, so the existing
tools (eval_policy.py, eval_standup.py, studio_eval.py, export_onnx.py, the Training Studio) can use it.

  python python/mlx_to_torch.py runs/<run>/model_3000.npz --task velocity --motor hd1910
  -> runs/<run>/model_3000.pt

Runs in the replica's PyTorch environment (it builds the real OnPolicyRunner and saves through it,
so the key layout is exactly what rsl_rl writes). Reads the .npz with numpy only; MLX not needed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armature_gym import ArmatureVecEnv  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from train import PARAMS, SCENES, train_cfg  # noqa: E402


def load_npz(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def mlp_state(w: dict, prefix: str) -> dict:
    """MLX MLP layers.{i}.weight/bias -> torch Sequential mlp.{0,2,4,6}.weight/bias (ELU between)."""
    out = {}
    for i in range(4):
        out[f"mlp.{2 * i}.weight"] = torch.from_numpy(w[f"{prefix}.layers.{i}.weight"].copy())
        out[f"mlp.{2 * i}.bias"] = torch.from_numpy(w[f"{prefix}.layers.{i}.bias"].copy())
    return out


def norm_state(w: dict, prefix: str) -> dict:
    return {f"obs_normalizer._mean": torch.from_numpy(w[f"{prefix}.mean"].copy()),
            f"obs_normalizer._var": torch.from_numpy(w[f"{prefix}.var"].copy()),
            f"obs_normalizer._std": torch.from_numpy(w[f"{prefix}.std"].copy()),
            f"obs_normalizer.count": torch.tensor(int(w[f"{prefix}.count"]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--task", default="velocity", choices=["velocity", "velocity-real", "standup", "standup-roll", "standup-roll2", "standup-smooth"])
    ap.add_argument("--motor", default="hd1910", choices=["hd1910", "xl330"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    src = Path(a.npz)
    w = load_npz(src)
    env = ArmatureVecEnv(str(SCENES[a.task]), str(PARAMS[a.motor]), 2, motor=a.motor, task=a.task, num_threads=1, device="cpu")
    runner = OnPolicyRunner(env, train_cfg(0, 0), log_dir=None, device="cpu")
    actor, critic = runner.alg.actor, runner.alg.critic

    a_sd = {**mlp_state(w, "actor.mlp"), **norm_state(w, "actor_norm"),
            "distribution.std_param": torch.from_numpy(w["actor.std_param"].copy())}
    c_sd = {**mlp_state(w, "critic"), **norm_state(w, "critic_norm")}
    for module, sd in ((actor, a_sd), (critic, c_sd)):
        want = module.state_dict()
        missing = set(want) - set(sd)
        extra = set(sd) - set(want)
        if missing or extra:
            raise SystemExit(f"key mismatch: missing {sorted(missing)} extra {sorted(extra)}")
        for k, v in sd.items():
            if tuple(want[k].shape) != tuple(v.shape):
                v = v.reshape(want[k].shape)
            sd[k] = v.to(want[k].dtype)
        module.load_state_dict(sd)

    it = int(w.get("meta.iteration", 0))
    out = Path(a.out) if a.out else src.with_suffix(".pt")
    saved = runner.alg.save()  # same layout as runner.save(), without the logger upload hook
    saved["iter"] = it
    saved["infos"] = {"converted_from": str(src), "learner": "mlx"}
    torch.save(saved, out)

    # Check: the torch actor reproduces the MLX actor (recomputed in numpy) on random observations.
    obs = np.random.default_rng(0).normal(size=(16, w["actor_norm.mean"].shape[-1])).astype(np.float32)
    actor.eval()
    with torch.no_grad():
        mean_t = actor(_obs_dict(runner, obs)).numpy()
    err = float(np.abs(mean_t - _numpy_actor(w, obs)).max())
    print(f"[mlx_to_torch] max |torch - reference| actor output = {err:.2e}")
    if err > 1e-4:
        raise SystemExit("converted actor does not match the MLX weights")
    print(f"[mlx_to_torch] wrote {out} (iteration {it})")
    env.close()


def _numpy_actor(w, obs):
    x = (obs - w["actor_norm.mean"]) / (w["actor_norm.std"] + 1e-2)
    for i in range(4):
        x = x @ w[f"actor.mlp.layers.{i}.weight"].T + w[f"actor.mlp.layers.{i}.bias"]
        if i < 3:
            x = np.where(x > 0, x, np.expm1(x))
    return x


def _obs_dict(runner, obs):
    from tensordict import TensorDict
    t = torch.from_numpy(obs)
    return TensorDict({"actor": t, "critic": torch.zeros(t.shape[0], runner.alg.critic.obs_normalizer._mean.shape[-1])},
                      batch_size=[t.shape[0]])


if __name__ == "__main__":
    main()
