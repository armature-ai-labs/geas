# SPDX-License-Identifier: Apache-2.0
"""A simulated SO-101 arm for trying `geas serve` without hardware.

Speaks LeRobot's async-inference protocol like `lerobot.async_inference.robot_client`: Ready, policy
instructions (6 joints, the cameras you name, 640x480), then one observation and one action chunk
about every half second, with changing camera frames and joint positions. Prints each round trip.

  .venv-serve/bin/python -m geas_vla.serve_sim --address 127.0.0.1:8080 --model <checkpoint> --cameras front,wrist [--policy-type pi0]
"""

import argparse
import pickle
import time

import grpc
import numpy as np
from lerobot.async_inference.helpers import RemotePolicyConfig, TimedObservation
from lerobot.transport import services_pb2, services_pb2_grpc
from lerobot.transport.utils import send_bytes_in_chunks

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--address", default="127.0.0.1:8080")
    ap.add_argument("--model", required=True, help="what the client asks the server to run (name or path)")
    ap.add_argument("--cameras", default="front,wrist")
    ap.add_argument("--policy-type", default="smolvla", choices=["smolvla", "pi0", "pi05"])
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--task", default="Pick up the red cube and place it in the box")
    a = ap.parse_args()
    cams = [c.strip() for c in a.cameras.split(",") if c.strip()]
    feats = {"observation.state": {"dtype": "float32", "shape": (6,), "names": [f"{j}.pos" for j in JOINTS]}}
    for c in cams:
        feats[f"observation.images.{c}"] = {"dtype": "image", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}
    stub = services_pb2_grpc.AsyncInferenceStub(grpc.insecure_channel(a.address))
    stub.Ready(services_pb2.Empty(), timeout=10)
    stub.SendPolicyInstructions(services_pb2.PolicySetup(data=pickle.dumps(
        RemotePolicyConfig(a.policy_type, a.model, feats, 50, "cpu"))), timeout=120)
    print(f"simulated SO-101 connected to {a.address}, cameras {cams}", flush=True)
    rng = np.random.default_rng(0)
    q = np.zeros(6)
    t_end, step = time.time() + a.seconds, 0
    while time.time() < t_end:
        q = q + rng.normal(0, 2, 6)
        raw = {f"{j}.pos": float(v) for j, v in zip(JOINTS, q)}
        for c in cams:
            raw[c] = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        raw["task"] = a.task
        t0 = time.perf_counter()
        obs = TimedObservation(timestamp=time.time(), observation=raw, timestep=step, must_go=True)
        try:
            stub.SendObservations(send_bytes_in_chunks(pickle.dumps(obs), services_pb2.Observation, log_prefix="", silent=True),
                                  timeout=10)
            reply = stub.GetActions(services_pb2.Empty(), timeout=10)
        except grpc.RpcError as e:
            print(f"server gone or not answering ({e.code().name}); stopping", flush=True)
            return
        n = len(pickle.loads(reply.data)) if reply.data else 0
        print(f"step {step}: {n} actions in {(time.perf_counter() - t0) * 1e3:.0f} ms", flush=True)
        step += 25  # the next request comes when half the chunk has been played
        time.sleep(max(0.0, 25 / a.fps - (time.perf_counter() - t0)))


if __name__ == "__main__":
    main()
