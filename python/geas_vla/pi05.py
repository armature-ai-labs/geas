# SPDX-License-Identifier: Apache-2.0
"""pi0.5 for geas serve, inference in Rust on ggml (crates/geas-vla, module geas_vla_native).

The model runs from a GGUF converted with QVAC's convert_pi05_to_gguf.py and checked against
LeRobot's PyTorch pi0.5 (docs/benchmark-log.md, 19 Dec 2026). Preprocessing follows LeRobot's
pi0.5 processors (lerobot/policies/pi05/processor_pi05.py, Apache-2.0):
  - state normalised to [-1, 1] by the checkpoint's quantile statistics (q01/q99) when it has them
    (lerobot/pi05_base has none: the state is used as it is, as LeRobot does);
  - prompt "Task: <task>, State: <256-bin state>;\\nAction: " tokenised with PaliGemma's tokenizer,
    padded to 200;
  - images resized with padding to 224 and scaled to [-1, 1];
  - actions unnormalised with the action quantiles when present.
Where the GGUF is looked up, in order: $GEAS_PI05_GGUF, the checkpoint folder, ../gguf next to it.
f16 files are preferred (exact against PyTorch, as fast as the compressed ones on Apple silicon).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from geas_vla.pi0 import resize_pad
from geas_vla.smolvla import to_chw01

MAX_DIM = 32


def find_gguf(ck: Path) -> Path:
    env = os.environ.get("GEAS_PI05_GGUF")
    if env:
        return Path(env).expanduser()
    for folder in (ck, ck / "gguf", ck.parent / "gguf"):
        files = sorted(folder.glob("*.gguf")) if folder.is_dir() else []
        if files:
            return next((f for f in files if "f16" in f.name), files[0])
    raise FileNotFoundError(
        f"no pi0.5 GGUF for {ck}: convert it with QVAC's convert_pi05_to_gguf.py "
        f"(--checkpoint {ck} --out {ck.parent / 'gguf' / 'pi05-f16.gguf'} --profile f16) or set GEAS_PI05_GGUF")


class Pi05:
    kind = "pi05"

    @classmethod
    def load(cls, checkpoint: str | Path, gguf: str | Path | None = None, force_cpu: bool = False) -> "Pi05":
        from geas_vla import geas_vla_native as native
        from geas_vla.pi0 import Pi0

        ck = Path(checkpoint)
        m = cls()
        m.cfg = json.loads((ck / "config.json").read_text())
        if m.cfg.get("type") != "pi05":
            raise ValueError(f"{ck} is a {m.cfg.get('type')!r} checkpoint, not pi05")
        m.gguf = Path(gguf) if gguf else find_gguf(ck)
        m.model = native.Pi05(str(m.gguf), force_cpu)
        m.backend = m.model.backend
        m.image_keys = [k for k, f in m.cfg["input_features"].items() if f["type"] == "VISUAL"][: m.model.num_cameras]
        m.state_dim = int(m.cfg["input_features"]["observation.state"]["shape"][0])
        m.action_dim = int(m.cfg["output_features"]["action"]["shape"][0])
        m.chunk = m.model.horizon
        # The PaliGemma tokenizer, found the same way as for pi0.
        Pi0._load_processors(m, ck, None)
        m.state_q = m._quantiles(ck, "policy_preprocessor*normalizer*.safetensors", "observation.state")
        m.action_q = m._quantiles(ck, "policy_postprocessor*unnormalizer*.safetensors", "action")
        m.normalization = {"state": "quantiles" if m.state_q else "identity", "action": "quantiles" if m.action_q else "identity"}
        m.last_timing = {}
        return m

    @staticmethod
    def _quantiles(ck: Path, pattern: str, key: str):
        from safetensors.numpy import load_file

        for f in sorted(ck.glob(pattern)):
            d = load_file(str(f))
            if f"{key}.q01" in d and f"{key}.q99" in d:
                return d[f"{key}.q01"].astype(np.float32), d[f"{key}.q99"].astype(np.float32)
        return None

    def prompt(self, task: str, state_norm: np.ndarray) -> str:
        bins = np.digitize(state_norm, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
        text = task.strip().replace("_", " ").replace("\n", " ")
        return f"Task: {text}, State: {' '.join(map(str, bins))};\nAction: "

    def predict_chunk(self, obs: dict, noise=None, seed: int | None = None):
        """obs: camera keys -> image (HWC/CHW, uint8 or [0,1]), observation.state, task.
        Returns (normalised [50, d], robot units [50, d])."""
        keys = [k for k in self.image_keys if k in obs]
        if not keys:
            raise ValueError(f"no camera image; expected some of {self.image_keys}")
        size = self.model.image_size
        images = []
        for k in keys:
            hwc = resize_pad(to_chw01(obs[k]).transpose(1, 2, 0)) * 2.0 - 1.0
            images.append(np.ascontiguousarray(hwc.transpose(2, 0, 1), np.float32).tobytes())
        st = np.asarray(obs["observation.state"], np.float32).reshape(-1)
        n = st.shape[0]
        if self.state_q:
            lo, hi = self.state_q[0][:n], self.state_q[1][:n]
            st = (st - lo) / (hi - lo + 1e-8) * 2.0 - 1.0
        ids = self.tokenizer.encode(self.prompt(str(obs.get("task") or ""), st), add_special_tokens=True).ids[: self.model.max_tokens]
        tok = np.full(self.model.max_tokens, self.pad_id, np.int32)
        tok[: len(ids)] = ids
        mask = np.zeros(self.model.max_tokens, np.uint8)
        mask[: len(ids)] = 1
        if noise is None:
            noise = np.random.default_rng(seed).standard_normal((self.chunk, MAX_DIM)).astype(np.float32)
        out, self.last_timing = self.model.infer(images, tok.tobytes(), mask.tobytes(), np.asarray(noise, np.float32).tobytes())
        x = np.frombuffer(out, np.float32).reshape(self.chunk, MAX_DIM)
        d = n if self.action_dim == MAX_DIM else self.action_dim
        norm = x[:, :d].copy()
        if self.action_q:
            lo, hi = self.action_q[0][:d], self.action_q[1][:d]
            return norm, (norm + 1.0) / 2.0 * (hi - lo) + lo
        return norm, norm.copy()
