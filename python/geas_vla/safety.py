"""Safety limits for served action chunks (Geas's safety layer; Commutator calls the same rules).

Every chunk a policy produces passes through `Limits.apply` before it leaves `geas serve`:

1. joint ranges: each joint target is clamped to [lo, hi] when a range is set for it;
2. first-step jump: the first action may differ from the joint positions in the observation the
   chunk was computed from by at most `max_jump` (a chunk that starts far from where the arm is
   would snap it there);
3. speed: consecutive actions may differ by at most speed x dt (dt = 1 / fps), body joints by
   `max_speed`, the gripper by `gripper_speed`.

Units are the robot's. LeRobot 0.6.1's SO-101 defaults to degrees for the body joints
(use_degrees=True) and 0..100 for the gripper; with use_degrees=False the body joints are -100..100.

Hold: while a hold is on, every chunk is the observed joint positions repeated, so the arm stays
where it was when the frame was taken. LeRobot's client merges a new chunk into its queue (0.3 old +
0.7 new by default; `--aggregate_fn_name=latest_only` replaces it) and asks for a new chunk about
once per half chunk, so a hold takes effect within about a second. It is a software stop: keep a
hand on the arm's power switch, and set the robot's own `max_relative_target` as a second layer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# LeRobot 0.6.1 SO-100/SO-101 joint names, in the order of observation.state.
SO101_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


@dataclass
class Limits:
    max_speed: float | None = 180.0  # body joints, units per second (degrees/s by default)
    gripper_speed: float | None = 200.0  # gripper, units per second (0..100 scale)
    max_jump: float | None = 20.0  # first action vs observed position, units
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)  # joint -> (lo, hi)
    enabled: bool = True

    @classmethod
    def load(cls, path: str | Path) -> "Limits":
        """JSON: {"max_speed": 120, "gripper_speed": 150, "max_jump": 15, "ranges": {"elbow_flex": [-90, 90]}}"""
        d = json.loads(Path(path).read_text())
        ranges = {str(k): (float(v[0]), float(v[1])) for k, v in (d.get("ranges") or {}).items()}
        for k, (lo, hi) in ranges.items():
            if not lo < hi:
                raise ValueError(f"range for {k}: low {lo} must be below high {hi}")
        lim = cls(ranges=ranges, enabled=bool(d.get("enabled", True)))
        for k in ("max_speed", "gripper_speed", "max_jump"):
            if k in d:
                v = d[k]
                if v is not None and float(v) <= 0:
                    raise ValueError(f"{k} must be positive or null")
                setattr(lim, k, None if v is None else float(v))
        return lim

    def describe(self) -> dict:
        return {"enabled": self.enabled, "max_speed": self.max_speed, "gripper_speed": self.gripper_speed,
                "max_jump": self.max_jump, "ranges": {k: list(v) for k, v in self.ranges.items()}}

    def apply(self, chunk: np.ndarray, state: np.ndarray | None, names: list[str] | None, dt: float,
              hold: bool = False) -> tuple[np.ndarray, int]:
        """Return (safe chunk, number of values changed). chunk: [n, d] robot units; state: [d] or None."""
        out = np.array(chunk, dtype=np.float64, copy=True)
        n, d = out.shape
        st = None
        if state is not None:
            st = np.asarray(state, np.float64).reshape(-1)
            if st.shape[0] != d:  # action and state disagree: only per-step speed limits apply
                st = None
        if hold and st is not None:
            held = np.repeat(st[None, :], n, axis=0)
            return held.astype(np.float32), int(np.count_nonzero(np.abs(held - out) > 1e-6))
        if not self.enabled:
            return out.astype(np.float32), 0
        names = [str(x).removesuffix(".pos") for x in (names or [])]
        if len(names) != d:
            names = [""] * d
        lo = np.full(d, -np.inf)
        hi = np.full(d, np.inf)
        for j, nm in enumerate(names):
            if nm in self.ranges:
                lo[j], hi[j] = self.ranges[nm]
        step = np.full(d, np.inf)
        for j, nm in enumerate(names):
            sp = self.gripper_speed if nm == "gripper" else self.max_speed
            if sp is not None:
                step[j] = sp * dt
        before = out.copy()
        out = np.clip(out, lo, hi)
        prev = st
        for i in range(n):
            if prev is not None:
                lim = step if i else (np.full(d, self.max_jump) if self.max_jump is not None else np.full(d, np.inf))
                if i == 0:
                    lim = np.maximum(lim, step)  # never tighter than one step of motion
                out[i] = np.clip(out[i], prev - lim, prev + lim)
                out[i] = np.clip(out[i], lo, hi)
            prev = out[i]
        changed = int(np.count_nonzero(np.abs(out - before) > 1e-6))
        return out.astype(np.float32), changed


def self_test() -> None:
    dt = 1 / 30
    lim = Limits(max_speed=90, gripper_speed=100, max_jump=10, ranges={"elbow_flex": (-50, 50)})
    names = [f"{j}.pos" for j in SO101_JOINTS]
    state = np.zeros(6)
    chunk = np.zeros((5, 6))
    chunk[:, 2] = 80  # elbow asks for 80 (range 50), far from 0
    chunk[:, 5] = 40  # gripper jump
    safe, changed = lim.apply(chunk, state, names, dt)
    assert changed > 0
    assert abs(safe[0, 2] - 10) < 1e-5, safe[0, 2]  # first step capped by max_jump (10 > 3/step)
    assert abs(safe[1, 2] - 13) < 1e-5, safe[1, 2]  # then 90 deg/s x dt = 3 per step
    assert safe[:, 2].max() <= 50 + 1e-6
    assert abs(safe[0, 5] - 10) < 1e-5 and abs(safe[1, 5] - (10 + 100 * dt)) < 1e-4
    held, _ = lim.apply(chunk, np.arange(6.0), names, dt, hold=True)
    assert np.allclose(held, np.arange(6.0)[None, :])
    off = Limits(enabled=False)
    same, c = off.apply(chunk, state, names, dt)
    assert c == 0 and np.allclose(same, chunk)
    print("safety self-test: PASS")


if __name__ == "__main__":
    self_test()
