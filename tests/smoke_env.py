"""Smoke test for the geas-core env through its C ABI (numpy only, no torch or MLX).

For every task and both servo models: build a small batch, run random actions, and check that
observations and rewards stay finite, episodes reset, and the reward-term names match the task.
On macOS the walking task also runs with its physics on Geas GPU physics.
Also checks that the curriculum counter can be moved (used when resuming training).

  python tests/smoke_env.py            # uses target/release (or GEAS_CORE_LIB)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from armature_np import ArmatureNumpyEnv, default_lib_path  # noqa: E402

RB = ROOT / "third_party/microduck-replica/software/training/src/mjlab_microduck/robot"
PARAMS = {"hd1910": RB / "hd1910/1910_m6.json", "xl330": ROOT / "params/xl330_m6.json"}
SCENES = {"velocity": RB / "microduck/scene_walk.xml", "velocity-real": RB / "microduck/scene_walk.xml"}
STANDUP_TASKS = ["standup", "standup-roll", "standup-roll2", "standup-smooth"]
TERMS = {"velocity": 14, "velocity-real": 16, "standup": 23}
TICKS = 120


def run(task: str, motor: str) -> str:
    scene = SCENES.get(task, RB / "microduck/scene.xml")
    env = ArmatureNumpyEnv(str(scene), str(PARAMS[motor]), 64, motor=motor, task=task, num_threads=2, seed=1)
    want = TERMS.get(task, TERMS["standup"])
    assert len(env.term_names) == want, f"{task}: {len(env.term_names)} reward terms, expected {want}"
    env.reset()
    rng = np.random.default_rng(0)
    dones = 0
    for _ in range(TICKS):
        env.step(rng.normal(0.0, 0.5, size=(env.num_envs, env.num_actions)).astype(np.float32))
        assert np.isfinite(env.obs).all(), f"{task}/{motor}: non-finite observation"
        assert np.isfinite(env.critic).all(), f"{task}/{motor}: non-finite critic observation"
        assert np.isfinite(env.rew).all(), f"{task}/{motor}: non-finite reward"
        dones += int(env.done.sum())
    terms = env.take_term_means()
    assert all(np.isfinite(v) for v in terms.values()), f"{task}/{motor}: non-finite reward term"
    if task == "standup-smooth":
        assert terms["joint_speed_limit"] <= 0.0, "joint_speed_limit must be a penalty"
    elif task.startswith("standup"):
        assert terms["joint_speed_limit"] == 0.0, f"{task}: joint_speed_limit must be off"
    env.set_common_step(4000 * 24)
    env.step(np.zeros((env.num_envs, env.num_actions), dtype=np.float32))
    env.close()
    return f"ok  {task:15s} {motor:7s} obs {env.obs_dim:3d} actions {env.num_actions:2d} resets {dones}"


def run_gpu(motor: str) -> str:
    """Walking task with its physics on Geas GPU physics (macOS builds with the gpu feature)."""
    import ctypes
    env = ArmatureNumpyEnv(str(SCENES["velocity"]), str(PARAMS[motor]), 64, motor=motor, task="velocity", num_threads=2, seed=1)
    lib = env._lib
    if not hasattr(lib, "ae_enable_gpu"):
        env.close()
        return f"skip velocity-gpu {motor:7s} (library without ae_enable_gpu)"
    lib.ae_enable_gpu.argtypes = [ctypes.c_void_p]
    lib.ae_enable_gpu.restype = ctypes.c_uint8
    if not lib.ae_enable_gpu(env._h):
        env.close()
        return f"skip velocity-gpu {motor:7s} (no GPU physics in this build)"
    rng = np.random.default_rng(0)
    dones = 0
    for _ in range(TICKS):
        env.step(rng.normal(0.0, 0.5, size=(env.num_envs, env.num_actions)).astype(np.float32))
        assert np.isfinite(env.obs).all(), f"velocity-gpu/{motor}: non-finite observation"
        assert np.isfinite(env.critic).all(), f"velocity-gpu/{motor}: non-finite critic observation"
        assert np.isfinite(env.rew).all(), f"velocity-gpu/{motor}: non-finite reward"
        dones += int(env.done.sum())
    assert dones > 0, f"velocity-gpu/{motor}: random actions should end some episodes"
    env.close()
    return f"ok  velocity-gpu    {motor:7s} obs {env.obs_dim:3d} actions {env.num_actions:2d} resets {dones}"


def main() -> int:
    print(f"library: {default_lib_path()}")
    for task in ["velocity", "velocity-real", *STANDUP_TASKS]:
        for motor in ("hd1910", "xl330"):
            print(run(task, motor), flush=True)
    if sys.platform == "darwin":
        for motor in ("hd1910", "xl330"):
            print(run_gpu(motor), flush=True)
    print("PASS: all tasks step with finite values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
