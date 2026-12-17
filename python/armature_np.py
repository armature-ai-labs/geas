"""Torch-free binding for the Rust env (armature-env cdylib): numpy views of its buffers.

Used by the MLX trainer (python/mlx_ppo.py), which must not depend on PyTorch. armature_gym.py
(the rsl_rl / PyTorch VecEnv) imports the loader from here.
"""

from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def default_lib_path() -> Path:
    """The geas-core cdylib. GEAS_CORE_LIB (or the older ARMATURE_ENV_LIB) overrides it, e.g. a second
    build dir while a run uses target/. Falls back to the pre-rename libarmature_env if that is all there is."""
    for var in ("GEAS_CORE_LIB", "ARMATURE_ENV_LIB"):
        if os.environ.get(var):
            return Path(os.environ[var])
    ext = "dylib" if platform.system() == "Darwin" else "so"
    rel = ROOT / "target" / "release"
    new, old = rel / f"libgeas_core.{ext}", rel / f"libarmature_env.{ext}"
    return new if new.exists() or not old.exists() else old


def _load(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    P, F32, U8, U32, F64 = ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double)
    lib.ae_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64]
    lib.ae_create.restype = P
    lib.ae_create_task.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64]
    lib.ae_create_task.restype = P
    lib.ae_term_names.argtypes = [P]
    lib.ae_term_names.restype = ctypes.c_char_p
    lib.ae_freeze_curriculum_at.argtypes = [P, ctypes.c_uint64]
    lib.ae_set_ground_mix.argtypes = [P, F64]
    if hasattr(lib, "ae_set_common_step"):  # resume helper; older builds do not have it
        lib.ae_set_common_step.argtypes = [P, ctypes.c_uint64]
    lib.ae_root_z_tilt.argtypes = [P, F64]
    if hasattr(lib, "ae_nq"):  # replay helpers; older builds of the library do not have them
        lib.ae_nq.argtypes = [P]
        lib.ae_nq.restype = ctypes.c_uint32
        lib.ae_qpos.argtypes = [P, ctypes.c_uint32, F64]
        lib.ae_qpos.restype = ctypes.c_uint8
    lib.ae_destroy.argtypes = [P]
    lib.ae_dims.argtypes = [P, U32]
    for fn, rt in (("ae_obs", F32), ("ae_critic", F32), ("ae_rew", F32), ("ae_done", U8), ("ae_timeout", U8)):
        getattr(lib, fn).argtypes = [P]
        getattr(lib, fn).restype = rt
    lib.ae_step.argtypes = [P, F32]
    lib.ae_reset.argtypes = [P]
    lib.ae_take_episode_stats.argtypes = [P, F64]
    lib.ae_set_episode_ticks.argtypes = [P, U32]
    lib.ae_get_episode_ticks.argtypes = [P, U32]
    lib.ae_take_term_means.argtypes = [P, ctypes.c_uint64, F64]
    return lib



class ArmatureNumpyEnv:
    """Same env as ArmatureVecEnv, with numpy in and out. Buffers are views of Rust memory that
    the next step overwrites: copy what you keep."""

    def __init__(self, model_xml, params_json, num_envs, motor="hd1910", task="velocity", num_threads=0,
                 seed=0, chunks_per_thread=4, lib_path=None):
        self._lib = _load(Path(lib_path) if lib_path else default_lib_path())
        self._h = self._lib.ae_create_task(model_xml.encode(), params_json.encode(), motor.encode(), task.encode(),
                                           num_envs, num_threads, chunks_per_thread, seed)
        if not self._h:
            raise RuntimeError("armature_env: could not create env (see stderr)")
        dims = (ctypes.c_uint32 * 5)()
        self._lib.ae_dims(self._h, dims)
        self.num_envs, self.num_actions, self.obs_dim, self.critic_dim, self.max_episode_length = (int(x) for x in dims)
        self.term_names = self._lib.ae_term_names(self._h).decode().split(",")
        n = self.num_envs

        def view(ptr, shape, dtype):
            return np.ctypeslib.as_array(ptr, shape=shape).view(dtype)

        self.obs = view(self._lib.ae_obs(self._h), (n, self.obs_dim), np.float32)
        self.critic = view(self._lib.ae_critic(self._h), (n, self.critic_dim), np.float32)
        self.rew = view(self._lib.ae_rew(self._h), (n,), np.float32)
        self.done = view(self._lib.ae_done(self._h), (n,), np.uint8)
        self.timeout = view(self._lib.ae_timeout(self._h), (n,), np.uint8)
        self._act = np.zeros((n, self.num_actions), dtype=np.float32)
        self._stats = (ctypes.c_double * 2)()
        self._term_buf = (ctypes.c_double * len(self.term_names))()
        self._ticks_since_terms = 0

    def reset(self):
        self._lib.ae_reset(self._h)

    def enable_gpu(self):
        """Step physics, servo model and reward sensors in Geas GPU physics (macOS builds with the
        `gpu` feature). Resets every env."""
        self._lib.ae_enable_gpu.argtypes = [ctypes.c_void_p]
        self._lib.ae_enable_gpu.restype = ctypes.c_uint8
        if not self._lib.ae_enable_gpu(self._h):
            raise RuntimeError("Geas GPU physics is not available in this build (macOS, feature gpu)")

    def step(self, actions: np.ndarray):
        self._act[:] = actions
        self._lib.ae_step(self._h, self._act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        self._ticks_since_terms += 1

    def set_episode_ticks(self, ticks: np.ndarray):
        t = np.ascontiguousarray(ticks.astype(np.uint32))
        self._lib.ae_set_episode_ticks(self._h, t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))

    def set_common_step(self, step: int):
        """Resume: move the curriculum to `step` env ticks (iteration x steps per iteration)."""
        if not hasattr(self._lib, "ae_set_common_step"):
            raise RuntimeError("this armature-env build has no ae_set_common_step; rebuild it")
        self._lib.ae_set_common_step(self._h, int(step))

    def take_episode_stats(self):
        self._lib.ae_take_episode_stats(self._h, self._stats)
        return int(self._stats[0]), float(self._stats[1])

    def take_term_means(self):
        self._lib.ae_take_term_means(self._h, max(self._ticks_since_terms, 1), self._term_buf)
        self._ticks_since_terms = 0
        return {k: float(self._term_buf[i]) for i, k in enumerate(self.term_names)}

    def close(self):
        if getattr(self, "_h", None):
            self._lib.ae_destroy(self._h)
            self._h = None

    def __del__(self):
        self.close()
