# SPDX-License-Identifier: Apache-2.0
"""End-to-end check of geas serve as a LeRobot robot client would use it.

Starts the server on a free localhost port, then, with LeRobot's own client-side pieces
(RemotePolicyConfig, TimedObservation, hw_to_dataset_features, send_bytes_in_chunks), plays an
SO-101 follower arm with two 640x480 cameras: Ready, SendPolicyInstructions, then for N steps
SendObservations + GetActions. Checks: each reply is `actions_per_chunk` TimedActions with 6 joint
values and timestamps 1/fps apart; the first chunk equals the model called directly on the same
observation with the same noise seed; prints round-trip and inference latency.

  .venv-serve/bin/python -m geas_vla.serve_check --model ../models/smolvla_base [--steps 20]
"""

import argparse
import pickle
import socket
import threading
import tempfile
from pathlib import Path
import time

import grpc
import numpy as np

from lerobot.async_inference.helpers import RemotePolicyConfig, TimedObservation
from lerobot.transport import services_pb2, services_pb2_grpc
from lerobot.transport.utils import send_bytes_in_chunks

from geas_vla import serve as S

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def features(cams):
    try:
        from lerobot.datasets.utils import hw_to_dataset_features
        hw = {f"{j}.pos": float for j in JOINTS}
        hw.update({c: (480, 640, 3) for c in cams})
        return hw_to_dataset_features(hw, "observation", use_video=False)
    except Exception:  # noqa: BLE001 - same layout written out
        f = {"observation.state": {"dtype": "float32", "shape": (6,), "names": [f"{j}.pos" for j in JOINTS]}}
        for c in cams:
            f[f"observation.images.{c}"] = {"dtype": "image", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}
        return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--policy-type", default="smolvla", choices=["smolvla", "pi0"])
    a = ap.parse_args()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    import json as _json
    feats_cfg = _json.loads((S.Models(None, a.dtype, False).resolve(a.model) / "config.json").read_text())["input_features"]
    cams = [k.removeprefix("observation.images.") for k, f in feats_cfg.items() if f["type"] == "VISUAL"][:2]
    fps = 30
    models = S.Models(None, a.dtype, False)
    hold_file = Path(tempfile.mkdtemp()) / "hold"
    svc = S.GeasPolicyServer(models, fps, 2.0, seed=1000, latency_log=None, hold_file=hold_file)
    server = grpc.server(S.futures.ThreadPoolExecutor(max_workers=4))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(svc, server)
    server.add_insecure_port(f"127.0.0.1:{port}")
    server.start()
    ch = grpc.insecure_channel(f"127.0.0.1:{port}")
    stub = services_pb2_grpc.AsyncInferenceStub(ch)

    stub.Ready(services_pb2.Empty())
    feats = features(cams)
    cfg = RemotePolicyConfig(policy_type=a.policy_type, pretrained_name_or_path=a.model, lerobot_features=feats,
                             actions_per_chunk=50, device="mps")
    t0 = time.perf_counter()
    stub.SendPolicyInstructions(services_pb2.PolicySetup(data=pickle.dumps(cfg)))
    print(f"policy loaded in {time.perf_counter() - t0:.1f} s")

    rng = np.random.default_rng(3)
    rt, inf, ok = [], [], True
    for step in range(a.steps):
        if step == 1:
            hold_file.touch()  # step 1: hold must return the observed joint positions
        elif step == 2:
            hold_file.unlink()
        raw = {f"{j}.pos": float(rng.uniform(-30, 30)) for j in JOINTS}
        for c in cams:
            raw[c] = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        raw["task"] = "Pick up the red cube and place it in the box."
        obs = TimedObservation(timestamp=time.time(), observation=raw, timestep=step * 50, must_go=True)
        t1 = time.perf_counter()
        stub.SendObservations(send_bytes_in_chunks(pickle.dumps(obs), services_pb2.Observation, log_prefix="", silent=True))
        reply = stub.GetActions(services_pb2.Empty())
        rt.append((time.perf_counter() - t1) * 1e3)
        inf.append(svc.stats[-1])
        acts = pickle.loads(reply.data) if reply.data else []
        good = (len(acts) == 50 and all(tuple(x.get_action().shape) == (6,) for x in acts)
                and abs((acts[1].get_timestamp() - acts[0].get_timestamp()) - 1 / fps) < 1e-6
                and acts[0].get_timestep() == step * 50)
        if step == 0:
            # The same observation, the same prepared inputs and noise seed, straight into the model.
            native = svc._prepare(obs)
            _, direct = svc.policy.predict_chunk(native, seed=1000)
            state = np.asarray(native["observation.state"], np.float32).reshape(-1)
            names = feats["observation.state"]["names"]
            limited, n_lim = svc.limits.apply(direct[:50], state, names, 1 / fps)
            served = np.stack([x.get_action().numpy() for x in acts])
            diff = float(np.abs(served - limited).max())
            steps = np.abs(np.diff(np.vstack([state[None], served]), axis=0))
            body_ok = steps[1:, :5].max() <= svc.limits.max_speed / fps + 1e-3
            grip_ok = steps[1:, 5].max() <= svc.limits.gripper_speed / fps + 1e-3
            jump_ok = steps[0].max() <= max(svc.limits.max_jump, svc.limits.max_speed / fps) + 1e-3
            raw_diff = float(np.abs(direct[:50] - limited).max())
            print(f"chunk 0: {len(acts)} actions x {served.shape[1]} joints; served vs direct model + safety limits "
                  f"max |diff| {diff:.2e}; limits changed {n_lim} values (up to {raw_diff:.1f}); "
                  f"speed ok {body_ok and grip_ok}, first-step jump ok {jump_ok}")
            good = good and diff < 1e-4 and body_ok and grip_ok and jump_ok
        if step == 1:
            served = np.stack([x.get_action().numpy() for x in acts])
            want = np.array([raw[f"{j}.pos"] for j in JOINTS], np.float32)
            hold_ok = bool(np.abs(served - want[None]).max() < 1e-4)
            print(f"chunk 1 with hold on: every action equals the observed position: {hold_ok}")
            good = good and hold_ok
        ok = ok and good
    rt_s, inf_s = sorted(rt[2:]), sorted(inf[2:])
    print(f"{a.steps} chunks ({a.dtype}, 2 cameras 640x480): round trip median {rt_s[len(rt_s)//2]:.0f} ms, "
          f"p90 {rt_s[int(0.9*(len(rt_s)-1))]:.0f} ms; inference median {inf_s[len(inf_s)//2]:.0f} ms")
    print("PASS" if ok else "FAIL")
    server.stop(0)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
