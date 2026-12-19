# SPDX-License-Identifier: Apache-2.0
"""geas serve: LeRobot 0.6.1 async-inference server for SmolVLA, inference on MLX (geas_vla).

Speaks LeRobot's AsyncInference gRPC service (Ready, SendPolicyInstructions, SendObservations,
GetActions) with LeRobot's own message classes, so `lerobot.async_inference.robot_client` (and any
client of LeRobot's PolicyServer) connects unchanged. Inference runs on the Apple GPU with
geas_vla.smolvla.SmolVLA (checked against mlx-smolvla 0.1.2, see README.md).

Security: LeRobot's protocol is unauthenticated gRPC carrying pickles, so a peer that can connect
can run code in this process. The server binds 127.0.0.1 unless --allow-remote is given; use that
only on a network you trust (e.g. a direct cable to the robot's computer).

Behaviour follows LeRobot's PolicyServer (lerobot/async_inference/policy_server.py, Apache-2.0):
one observation slot (newest wins), observations similar to the last one processed are skipped
unless must_go, actions are timestamped at 1/fps steps from the observation.

  python -m geas_vla.serve --model ~/models/smolvla_base [--port 8080] [--dtype bfloat16]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import pickle  # LeRobot's wire protocol
import threading
import time
from concurrent import futures
from pathlib import Path
from queue import Empty, Queue

import grpc
import mlx.core as mx
import numpy as np
import torch
from lerobot.async_inference.helpers import (
    RemotePolicyConfig,
    TimedAction,
    TimedObservation,
    observations_similar,
    raw_observation_to_observation,
)
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.transport import services_pb2, services_pb2_grpc
from lerobot.transport.utils import MAX_MESSAGE_SIZE

from geas_vla.safety import Limits
from geas_vla.smolvla import SmolVLA

LOG = logging.getLogger("geas.serve")
MAX_OBS_BYTES = 64 * 1024 * 1024


def is_loopback(host: str) -> bool:
    import ipaddress

    h = host.strip().strip("[]")
    if h.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


class Models:
    """Loads checkpoints by path or Hugging Face id (local folders and the HF cache first)."""

    def __init__(self, models_dir: Path | None, dtype: str, allow_download: bool):
        self.models_dir, self.dtype, self.allow_download = models_dir, dtype, allow_download
        self.cache: dict[str, SmolVLA] = {}

    def resolve(self, name: str) -> Path:
        p = Path(name).expanduser()
        if p.is_dir():
            return p
        if self.models_dir is not None:
            for cand in (self.models_dir / name, self.models_dir / name.split("/")[-1]):
                if cand.is_dir():
                    return cand
        from huggingface_hub import snapshot_download

        try:
            return Path(snapshot_download(name, local_files_only=not self.allow_download))
        except Exception as e:  # noqa: BLE001
            hint = "" if self.allow_download else " (not on this Mac; run with --allow-download to fetch it)"
            raise FileNotFoundError(f"model {name!r} not found{hint}: {e}") from e

    def get(self, name: str) -> SmolVLA:
        # Cached by folder, so "smolvla_base", its HF id and its path share one loaded (and warmed) model.
        key = str(self.resolve(name).resolve())
        if key not in self.cache:
            t0 = time.perf_counter()
            kind = json.loads((Path(key) / "config.json").read_text()).get("type")
            if kind == "pi0":
                from geas_vla.pi0 import Pi0

                self.cache[key] = Pi0.load(key, dtype=self.dtype or "float32")
            elif kind == "pi05":
                from geas_vla.pi05 import Pi05

                self.cache[key] = Pi05.load(key)  # Rust on ggml (geas-vla); dtype is fixed by the GGUF
            elif kind == "smolvla":
                self.cache[key] = SmolVLA.load(key, dtype=self.dtype or "float16", fuse=True)
            else:
                raise ValueError(f"{key} is a {kind!r} checkpoint; geas serve runs smolvla, pi0 and pi05")
            self.cache[key].kind = kind
            LOG.info("loaded %s (%s) in %.1f s", key, self.dtype, time.perf_counter() - t0)
        return self.cache[key]


def parse_rename(text: str | None) -> dict[str, str]:
    """'front=camera1,wrist=camera2' -> {'observation.images.front': 'observation.images.camera1', ...}."""
    out = {}
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        a, sep, b = part.partition("=")
        if not sep or not a.strip() or not b.strip():
            raise ValueError(f"bad --rename entry {part!r}; use robot_camera=model_input")
        full = lambda s: s if s.startswith("observation.") else f"observation.images.{s}"  # noqa: E731
        out[full(a.strip())] = full(b.strip())
    return out


class Status:
    """A small JSON file the desktop app reads: state, client, counters. Written atomically, at most
    5 times a second unless forced."""

    def __init__(self, path: Path | None, **fixed):
        self.path, self.d, self.t = path, {"pid": os.getpid(), "started": time.time(), **fixed}, 0.0
        self.lock = threading.Lock()

    def set(self, force: bool = False, **kw):
        with self.lock:
            self.d.update(kw)
            self.d["updated"] = time.time()
            if self.path is None or (not force and time.time() - self.t < 0.2):
                return
            self.t = time.time()
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.d))
            os.replace(tmp, self.path)

    def add(self, key: str, n: int = 1, **kw):
        with self.lock:
            self.d[key] = self.d.get(key, 0) + n
        self.set(**kw)


class GeasPolicyServer(services_pb2_grpc.AsyncInferenceServicer):
    def __init__(self, models: Models, fps: int, obs_timeout: float, seed: int | None, latency_log: Path | None,
                 rename: dict[str, str] | None = None, status: Status | None = None,
                 limits: Limits | None = None, hold_file: Path | None = None):
        self.models, self.dt, self.obs_timeout, self.seed = models, 1.0 / fps, obs_timeout, seed
        self.limits = limits if limits is not None else Limits()
        self.hold_file = hold_file
        self.default_rename = dict(rename or {})
        self.status = status or Status(None)
        self.lock = threading.RLock()
        self.infer_lock = threading.Lock()
        self.policy: SmolVLA | None = None
        self.policy_name: str | None = None
        self.features: dict | None = None
        self.rename: dict[str, str] = {}
        self.actions_per_chunk = 50
        self.queue: Queue = Queue(maxsize=1)
        self.last_obs: TimedObservation | None = None
        self.predicted: set[int] = set()
        self.generation = 0
        self.npred = 0
        self.latency_log = open(latency_log, "a", buffering=1) if latency_log else None
        self.stats: list[float] = []

    # -- session
    def _reset(self):
        with self.lock:
            self.generation += 1
            self.queue = Queue(maxsize=1)
            self.last_obs = None
            self.predicted = set()

    def Ready(self, request, context):  # noqa: N802
        self._reset()
        LOG.info("client ready: %s", context.peer())
        self.status.set(force=True, peer=context.peer(), client_since=time.time(), state="client connected")
        return services_pb2.Empty()

    def SendPolicyInstructions(self, request, context):  # noqa: N802
        try:
            spec = pickle.loads(request.data)  # LeRobot protocol (trusted peers only)
        except Exception as e:  # noqa: BLE001
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"bad policy instructions: {e}")
        if not isinstance(spec, RemotePolicyConfig):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"expected RemotePolicyConfig, got {type(spec).__name__}")
        if spec.policy_type not in ("smolvla", "pi0", "pi05"):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"geas serve runs smolvla, pi0 and pi05, not {spec.policy_type!r}")
        try:
            with self.infer_lock:
                policy = self.models.get(spec.pretrained_name_or_path)
        except Exception as e:  # noqa: BLE001
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"could not load {spec.pretrained_name_or_path!r}: {e}")
        if getattr(policy, "kind", spec.policy_type) != spec.policy_type:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT,
                          f"{spec.pretrained_name_or_path!r} is a {policy.kind} checkpoint, not {spec.policy_type}")
        n = int(spec.actions_per_chunk)
        if not 0 < n <= policy.chunk:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"actions_per_chunk must be 1..{policy.chunk}")
        # The client's rename map if it sent one (LeRobot 0.6.1's robot client sends none), else --rename.
        rename = dict(getattr(spec, "rename_map", None) or {}) or dict(self.default_rename)
        images = {rename.get(k, k) for k, f in spec.lerobot_features.items()
                  if k.startswith("observation.images.") and f.get("dtype") in ("image", "video")}
        unknown = images - set(policy.image_keys)
        if unknown:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT,
                          f"cameras {sorted(unknown)} are not inputs of this checkpoint ({policy.image_keys}); use rename_map")
        with self.lock:
            self.policy, self.policy_name = policy, spec.pretrained_name_or_path
            self.features, self.rename, self.actions_per_chunk = dict(spec.lerobot_features), rename, n
        self._reset()
        LOG.info("policy %s, %d actions per chunk, cameras %s", spec.pretrained_name_or_path, n, sorted(images))
        cams = {k.removeprefix("observation.images."): rename.get(k, k).removeprefix("observation.images.")
                for k, f in spec.lerobot_features.items()
                if k.startswith("observation.images.") and f.get("dtype") in ("image", "video")}
        st = spec.lerobot_features.get("observation.state", {})
        self.status.set(force=True, state="serving", client_policy=spec.pretrained_name_or_path,
                        actions_per_chunk=n, cameras=cams, joints=(list(st.get("shape") or [None])[0]),
                        joint_names=st.get("names"))
        return services_pb2.Empty()

    # -- observations
    def SendObservations(self, request_iterator, context):  # noqa: N802
        if self.policy is None:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "send policy instructions first")
        buf = bytearray()
        ended = False
        for msg in request_iterator:
            if msg.transfer_state == services_pb2.TRANSFER_BEGIN:
                buf = bytearray()
            buf.extend(msg.data)
            if len(buf) > MAX_OBS_BYTES:
                context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "observation too large")
            if msg.transfer_state == services_pb2.TRANSFER_END:
                ended = True
        if not ended:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "observation stream did not end")
        try:
            obs = pickle.loads(bytes(buf))  # LeRobot protocol (trusted peers only)
        except Exception as e:  # noqa: BLE001
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"bad observation: {e}")
        if not isinstance(obs, TimedObservation):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"expected TimedObservation, got {type(obs).__name__}")
        obs._geas_rx = time.perf_counter()
        with self.lock:
            fresh = obs.must_go or self.last_obs is None or (
                obs.timestep not in self.predicted
                and not observations_similar(obs, self.last_obs, lerobot_features=self.features)
            )
            if fresh:
                if self.queue.full():
                    try:
                        self.queue.get_nowait()
                    except Empty:
                        pass
                self.queue.put_nowait(obs)
        task = None
        try:
            task = obs.get_observation().get("task")
        except Exception:  # noqa: BLE001
            pass
        self.status.add("received", last_obs_at=time.time(), **({"task": str(task)} if task else {}))
        self.status.add("used" if fresh else "skipped")
        return services_pb2.Empty()

    def _policy_image_features(self) -> dict:
        out = {}
        for k, f in self.features.items():
            if k.startswith("observation.images.") and f.get("dtype") in ("image", "video"):
                shape = self.policy.cfg["input_features"][self.rename.get(k, k)]["shape"]
                out[k] = PolicyFeature(type=FeatureType.VISUAL, shape=tuple(shape))
        return out

    def _prepare(self, obs: TimedObservation) -> dict:
        prepared = raw_observation_to_observation(obs.get_observation(), self.features, self._policy_image_features())
        native = {}
        for k, v in prepared.items():
            k = self.rename.get(k, k)
            if isinstance(v, torch.Tensor):
                a = v.detach().cpu().numpy()
                if a.ndim in (2, 4) and a.shape[0] == 1:
                    a = a[0]
                native[k] = np.ascontiguousarray(a)
            else:
                native[k] = v
        return native

    # -- actions
    def GetActions(self, request, context):  # noqa: N802
        with self.infer_lock:
            if self.policy is None:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, "send policy instructions first")
            gen = self.generation
            try:
                obs = self.queue.get(timeout=self.obs_timeout)
            except Empty:
                return services_pb2.Actions()
            with self.lock:
                self.predicted.add(obs.timestep)
                self.last_obs = obs
            t0 = time.perf_counter()
            try:
                native = self._prepare(obs)
                seed = None
                if self.seed is not None:
                    seed, self.npred = self.seed + self.npred, self.npred + 1
                _, robot = self.policy.predict_chunk(native, seed=seed)
            except Exception as e:  # noqa: BLE001
                LOG.exception("inference failed")
                context.abort(grpc.StatusCode.INTERNAL, f"inference failed: {e}")
            # Safety layer: joint ranges, first-step jump and speed limits, or hold (see safety.py).
            st = native.get("observation.state")
            names = (self.features or {}).get("observation.state", {}).get("names")
            hold = bool(self.hold_file and self.hold_file.exists())
            robot, changed = self.limits.apply(np.asarray(robot[: self.actions_per_chunk], np.float32),
                                               None if st is None else np.asarray(st, np.float32).reshape(-1),
                                               names, self.dt, hold=hold)
            t1 = time.perf_counter()
            if gen != self.generation:
                context.abort(grpc.StatusCode.CANCELLED, "session changed during inference")
            actions = [
                TimedAction(timestamp=obs.timestamp + i * self.dt, timestep=obs.timestep + i,
                            action=torch.from_numpy(np.asarray(robot[i], np.float32).copy()))
                for i in range(self.actions_per_chunk)
            ]
            ms = (t1 - t0) * 1e3
            self.stats.append(ms)
            self.status.add("chunks", last_chunk_at=time.time(), last_inference_ms=round(ms, 1), hold=hold)
            if changed and not hold:
                self.status.add("chunks_limited")
                self.status.add("values_limited", changed)
            if len(self.stats) % 20 == 0:
                s = sorted(self.stats[-100:])
                LOG.info("chunks %d, inference median %.0f ms, p90 %.0f ms", len(self.stats), s[len(s) // 2], s[int(0.9 * (len(s) - 1))])
            if self.latency_log:
                self.latency_log.write(json.dumps({
                    "t": time.time(), "timestep": obs.timestep, "inference_ms": ms,
                    "receive_to_chunk_ms": (t1 - getattr(obs, "_geas_rx", t0)) * 1e3,
                    "client_to_chunk_ms": time.time() * 1e3 - obs.timestamp * 1e3,
                    "actions": len(actions), "policy": self.policy_name, "limited": changed, "hold": hold}) + "\n")
            return services_pb2.Actions(data=pickle.dumps(actions))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="geas serve", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=None, help="preload this checkpoint (folder or HF id); clients name theirs")
    ap.add_argument("--models-dir", default=os.environ.get("GEAS_MODELS"), help="folder searched for HF ids by name")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--allow-remote", action="store_true", help="bind a non-loopback address (trusted networks only)")
    ap.add_argument("--allow-download", action="store_true", help="fetch checkpoints from Hugging Face when missing")
    ap.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default=None,
                    help="default per model on the M2 Max: SmolVLA float16 (fastest, 0.09%% mean difference from "
                         "float32), pi0 float32 (fastest for pi0: 661 ms vs 839 ms float16 with two cameras)")
    ap.add_argument("--fps", type=int, default=30, help="robot control rate; action timestamps are 1/fps apart")
    ap.add_argument("--obs-timeout", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=None, help="fixed noise seeds (repeatable chunks)")
    ap.add_argument("--latency-log", default=None, help="append one JSON line per action chunk")
    ap.add_argument("--rename", default=None,
                    help="robot camera -> model input, e.g. front=camera1,wrist=camera2 (used when the client sends none)")
    ap.add_argument("--status-file", default=None, help="keep a small JSON status here (the desktop app reads it)")
    ap.add_argument("--limits", default=None, help="safety limits JSON (max_speed, gripper_speed, max_jump, ranges)")
    ap.add_argument("--max-speed", type=float, default=None, help="body joints, robot units per second (default 180)")
    ap.add_argument("--max-jump", type=float, default=None, help="first action vs observed position (default 20)")
    ap.add_argument("--no-limits", action="store_true", help="send chunks unchanged (hold still works)")
    ap.add_argument("--hold-file", default=None, help="while this file exists every chunk holds the observed position")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s geas serve: %(message)s", datefmt="%H:%M:%S")
    if not is_loopback(a.host) and not a.allow_remote:
        ap.error("LeRobot's protocol is unauthenticated pickle: binding a non-loopback address needs --allow-remote")
    try:
        rename = parse_rename(a.rename)
    except ValueError as e:
        ap.error(str(e))
    try:
        limits = Limits.load(a.limits) if a.limits else Limits()
    except (OSError, ValueError) as e:
        ap.error(f"--limits: {e}")
    if a.max_speed is not None:
        limits.max_speed = a.max_speed
    if a.max_jump is not None:
        limits.max_jump = a.max_jump
    if a.no_limits:
        limits.enabled = False
    status = Status(Path(a.status_file) if a.status_file else None, limits=limits.describe(), model=a.model, dtype=a.dtype, host=a.host,
                    port=a.port, fps=a.fps, rename={k.removeprefix("observation.images."): v.removeprefix("observation.images.")
                                                    for k, v in rename.items()},
                    received=0, used=0, skipped=0, chunks=0, chunks_limited=0, values_limited=0)
    status.set(force=True, state="loading model")
    models = Models(Path(a.models_dir).expanduser() if a.models_dir else None, a.dtype, a.allow_download)
    try:
        if a.model:
            p = models.get(a.model)
            status.set(force=True, state="warming up", model_path=str(models.resolve(a.model).resolve()),
                       model_cameras=[k.removeprefix("observation.images.") for k in p.image_keys],
                       model_joints=p.state_dim, chunk=p.chunk)
            # Warm up so the first robot chunk does not pay for kernel compilation.
            dummy = {k: np.zeros((480, 640, 3), np.uint8) for k in p.image_keys}
            dummy["observation.state"] = np.zeros(p.state_dim, np.float32)
            dummy["task"] = "warm up"
            for _ in range(2):
                p.predict_chunk(dummy, seed=0)
            if len(p.image_keys) > 2:  # robots usually have two cameras: compile that shape too
                two = {k: v for k, v in dummy.items() if k not in p.image_keys[2:]}
                p.predict_chunk(two, seed=0)
    except Exception as e:
        status.set(force=True, state="failed", error=f"{type(e).__name__}: {e}")
        raise
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=[
        ("grpc.max_receive_message_length", MAX_MESSAGE_SIZE), ("grpc.max_send_message_length", MAX_MESSAGE_SIZE)])
    svc = GeasPolicyServer(models, a.fps, a.obs_timeout, a.seed, Path(a.latency_log) if a.latency_log else None,
                           rename=rename, status=status, limits=limits,
                           hold_file=Path(a.hold_file) if a.hold_file else None)
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(svc, server)
    host = f"[{a.host}]" if ":" in a.host and not a.host.startswith("[") else a.host
    try:
        port = server.add_insecure_port(f"{host}:{a.port}")
    except RuntimeError:
        port = 0
    if port == 0:
        status.set(force=True, state="failed", error=f"could not listen on {host}:{a.port} (port in use?)")
        raise SystemExit(f"could not bind {host}:{a.port}")
    server.start()
    status.set(force=True, state="ready", address=f"{host}:{port}")
    LOG.info("serving on %s:%d for LeRobot clients (MLX %s, %s)%s", host, port, mx.__version__, a.dtype or "per-model default",
             "" if is_loopback(a.host) else "  WARNING: reachable from the network; trusted peers only")
    import signal

    def _term(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)  # also when started with Ctrl-C ignored (a shell's background job)
    try:
        # Wake twice a second so Ctrl-C and SIGTERM reach Python (a bare wait blocks them).
        while server.wait_for_termination(timeout=0.5):  # True = timed out, still serving
            pass
    except KeyboardInterrupt:
        pass
    finally:
        status.set(force=True, state="stopped")
        server.stop(grace=1).wait()


if __name__ == "__main__":
    main()
