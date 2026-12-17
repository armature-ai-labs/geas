"""Python binding for the Rust env (armature-env cdylib) as an rsl_rl VecEnv.

The Rust env owns its observation / reward / done buffers at fixed addresses. They are wrapped
once with numpy (zero-copy) and handed to torch; only actions cross the boundary each tick.
Matches the contract of mjlab's RslRlVecEnvWrapper: TensorDict obs with "actor" and "critic"
groups, long dones, extras["time_outs"].
"""

from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path

import numpy as np
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from armature_np import ROOT, _load, default_lib_path  # noqa: E402,F401  (torch-free core)
TERM_NAMES = [
    "track_lin", "track_ang", "upright", "pose", "body_ang_vel", "angmom", "dof_pos_limits",
    "action_rate", "air_time", "foot_clearance", "foot_swing", "foot_slip", "self_collision", "head_pose",
]


class ArmatureVecEnv(VecEnv):
    def __init__(
        self,
        model_xml: str,
        params_json: str,
        num_envs: int,
        motor: str = "hd1910",
        task: str = "velocity",
        num_threads: int = 0,
        device: str = "cpu",
        seed: int = 0,
        chunks_per_thread: int = 4,
        lib_path: str | None = None,
    ):
        self._lib = _load(Path(lib_path) if lib_path else default_lib_path())
        self._h = self._lib.ae_create_task(model_xml.encode(), params_json.encode(), motor.encode(), task.encode(), num_envs, num_threads, chunks_per_thread, seed)
        if not self._h:
            raise RuntimeError("armature_env: could not create env (see stderr)")
        dims = (ctypes.c_uint32 * 5)()
        self._lib.ae_dims(self._h, dims)
        self.num_envs, self.num_actions, self.obs_dim, self.critic_dim, self.max_episode_length = (int(x) for x in dims)
        self.device = torch.device(device)
        self.task = task
        self.term_names = self._lib.ae_term_names(self._h).decode().split(",")
        self.cfg = {"env": f"armature-env {task} MicroDuck ({motor})"}

        def view(ptr, shape, dtype):
            return np.ctypeslib.as_array(ptr, shape=shape).view(dtype)

        n = self.num_envs
        self._obs = torch.from_numpy(view(self._lib.ae_obs(self._h), (n, self.obs_dim), np.float32))
        self._critic = torch.from_numpy(view(self._lib.ae_critic(self._h), (n, self.critic_dim), np.float32))
        self._rew = torch.from_numpy(view(self._lib.ae_rew(self._h), (n,), np.float32))
        self._done = torch.from_numpy(view(self._lib.ae_done(self._h), (n,), np.uint8))
        self._timeout = torch.from_numpy(view(self._lib.ae_timeout(self._h), (n,), np.uint8))
        self._act = np.zeros((n, self.num_actions), dtype=np.float32)
        self._stats = (ctypes.c_double * 2)()
        self._ticks = np.zeros(n, dtype=np.uint32)
        self._term_buf = (ctypes.c_double * len(self.term_names))()
        self._ticks_since_terms = 0

    # ── rsl_rl VecEnv contract ──
    @property
    def episode_length_buf(self) -> torch.Tensor:
        self._lib.ae_get_episode_ticks(self._h, self._ticks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
        return torch.from_numpy(self._ticks.astype(np.int64)).to(self.device)

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        t = np.ascontiguousarray(value.detach().cpu().numpy().astype(np.uint32))
        self._lib.ae_set_episode_ticks(self._h, t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))

    def _obs_td(self) -> TensorDict:
        # Clone: the Rust buffers are overwritten on the next tick and PPO keeps references.
        return TensorDict(
            {"actor": self._obs.clone().to(self.device), "critic": self._critic.clone().to(self.device)},
            batch_size=[self.num_envs],
            device=self.device,
        )

    def get_observations(self) -> TensorDict:
        return self._obs_td()

    def reset(self):
        self._lib.ae_reset(self._h)
        return self._obs_td(), {}

    def step(self, actions: torch.Tensor):
        self._act[:] = actions.detach().to("cpu", torch.float32).numpy()
        self._lib.ae_step(self._h, self._act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        self._ticks_since_terms += 1
        extras = {"time_outs": self._timeout.to(torch.bool).clone().to(self.device)}
        return (
            self._obs_td(),
            self._rew.clone().to(self.device),
            self._done.to(torch.long).clone().to(self.device),
            extras,
        )

    # ── extras for logging ──
    def take_episode_stats(self) -> tuple[int, float]:
        self._lib.ae_take_episode_stats(self._h, self._stats)
        return int(self._stats[0]), float(self._stats[1])

    def take_term_means(self) -> dict[str, float]:
        self._lib.ae_take_term_means(self._h, max(self._ticks_since_terms, 1), self._term_buf)
        self._ticks_since_terms = 0
        return {k: float(self._term_buf[i]) for i, k in enumerate(self.term_names)}

    # ── evaluation helpers ──
    def freeze_curriculum_at(self, step: int) -> None:
        self._lib.ae_freeze_curriculum_at(self._h, step)

    def set_ground_mix(self, mix) -> None:
        m = (ctypes.c_double * 4)(*mix)
        self._lib.ae_set_ground_mix(self._h, m)

    def root_z_tilt(self) -> np.ndarray:
        out = np.zeros(2 * self.num_envs, dtype=np.float64)
        self._lib.ae_root_z_tilt(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return out.reshape(self.num_envs, 2)

    def qpos(self, index: int = 0) -> np.ndarray:
        out = np.zeros(self._lib.ae_nq(self._h), dtype=np.float64)
        if not self._lib.ae_qpos(self._h, index, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))):
            raise IndexError(index)
        return out

    def close(self) -> None:
        if getattr(self, "_h", None):
            self._lib.ae_destroy(self._h)
            self._h = None

    def __del__(self):
        self.close()
