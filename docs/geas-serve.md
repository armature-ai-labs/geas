# geas serve: SmolVLA for LeRobot robots, on the Apple GPU

`geas serve` runs a SmolVLA policy with Geas's MLX port (`python/geas_vla/smolvla.py`) behind
LeRobot's async-inference gRPC service, so an unchanged LeRobot robot client (for example
`lerobot.async_inference.robot_client` driving an SO-101 follower arm) can use a Mac as its policy
server.

```
geas serve --model smolvla_base            # checkpoint folder, or a name in ../models, or a HF id
geas serve --model ~/models/my_so101_policy --port 8080 --fps 30 --latency-log serve.jsonl
```

Setup (once): a Python environment with MLX and LeRobot's protocol classes.

```
uv venv .venv-serve --python 3.12
uv pip install --python .venv-serve/bin/python "lerobot[async]==0.6.1" "mlx==0.32.5" tokenizers huggingface_hub safetensors
```

## Security

LeRobot's protocol is unauthenticated gRPC carrying Python pickles: anyone who can connect can run
code in the server process. `geas serve` binds 127.0.0.1 and refuses any other address unless
`--allow-remote` is given. Use that only on a network you trust (a direct cable or a private LAN
to the robot's computer). Checkpoints are not downloaded unless `--allow-download` is given.

## Protocol behaviour

Follows LeRobot 0.6.1's PolicyServer (Apache-2.0), checked against mlx-smolvla's server:
`Ready` clears the session; `SendPolicyInstructions` takes a `RemotePolicyConfig` (policy type
`smolvla`, `actions_per_chunk` up to the checkpoint's chunk size, `rename_map` for camera names);
`SendObservations` keeps only the newest observation and skips ones similar to the last one used
unless `must_go`; `GetActions` returns `actions_per_chunk` `TimedAction`s, 1/fps apart.

## Checks and latency (M2 Max, 17 Dec 2026)

`python -m geas_vla.serve_check --model <ckpt>` plays an SO-101 client with two 640x480 cameras
through the real gRPC service: 50 x 6 actions per chunk, timestamps 1/fps apart, and the served
chunk equals the model called directly (max difference 0). PASS.

`python -m geas_vla.bench_latency --model <ckpt>` (idle GPU, two cameras, median of 20):

| Variant | Total | Preprocess | Vision | Decoder | Denoise (10 steps) | vs fp32, mean / max |
|---|---:|---:|---:|---:|---:|---|
| fp32, NumPy preprocessing (reference) | 176 ms | 14.7 | 70.8 | 19.6 | 74.5 | 0 |
| fp32, fast path | 154 ms | 2.9 | 66.4 | 23.6 | 77.4 | 9e-7 / 4e-6 |
| bf16, fast path | 146 ms | 2.6 | 64.6 | 22.7 | 76.6 | 0.55% / 3.3% |
| **fp16, fast path (default)** | **128 ms** | 2.8 | 54.2 | 19.5 | 67.8 | **0.09% / 0.44%** |

Errors are relative to the spread of the reference action chunk. Fast path: images resized on the
GPU (same arithmetic as NumPy), vision tower, decoder and all 10 Euler steps compiled with
`mx.compile`, q/k/v and gate/up weights concatenated (fewer, larger matmuls). fp16 is both the
fastest and the closest to fp32: Apple GPUs run fp16 natively, and its 10-bit mantissa beats bf16's
7 bits; SmolVLA's activations stay well inside fp16's range.

End to end through gRPC (serve_check, 30 chunks): **134 ms median, 141 ms p90** round trip, of which
127 ms is inference. Target was under 150 ms with two cameras.

Earlier (16 Dec): mlx-smolvla 0.1.2 reference 210 ms fp32 / 220 ms bf16; our first port 179 / 168 ms.

## In the desktop app (Serve)

Serve in the app's sidebar (a green dot while a model is being served):

- **Setup:** pick a SmolVLA checkpoint (found in `models/` next to the workspace, `GEAS_MODELS`, or
  the Hugging Face cache, or give a folder), precision (fp16 recommended), control rate, port (a
  free one is suggested: Docker often holds 8080), and which robot camera feeds which model input.
  Only this Mac can connect unless you choose "This network" (with the no-password warning).
- **Running:** robot connected or waiting, model time and round trip (median and 90th percentile,
  last 100 chunks), chunks served, frames skipped, the last 60 round trips against the 150 ms
  target, where the time goes, and the exact `lerobot.async_inference.robot_client` command for the
  arm (task, serial port and arm id filled in as you type). "Test with a simulated arm" runs
  `python -m geas_vla.serve_sim` against the server for 30 s.
- Files: `runs/serve/` (server log, status, latency log per start).

Under the hood the app runs `geas serve --model <folder> --dtype ... --port ... --fps ...
--latency-log ... --status-file ... [--rename front=camera1,wrist=camera2] [--host 0.0.0.0
--allow-remote]`. `--rename` maps robot camera names to model inputs on the server, because
LeRobot 0.6.1's robot client sends no rename map. The server now stops cleanly on Ctrl-C and
SIGTERM and writes its state (loading model, warming up, ready, serving, failed, stopped) to the
status file. Clients that name the model by folder name, Hugging Face id or path all share the
one preloaded, warmed-up copy.

Checked on the M2 Max: the app's own commands drive a real server and a simulated arm end to end
(`cargo test --release -- --ignored` in apps/geas-desktop/src-tauri with GEAS_WORKSPACE set):
9 chunks with front -> camera1 and wrist -> camera2, model time 128 ms, round trip 135 ms median
and 145 ms p90, clean stop. Not yet run with a real SO-101.

## Next

- First run on a real SO-101 arm in the lab.
- Save served episodes as a LeRobot dataset (the app's "Save episodes for fine-tuning", shown as coming next).
- Fine-tune on SO-101 recordings from the lab arms (LeRobot datasets; about 50 episodes per task).
- A Rust front end for `geas serve` once the Python server has run on the arms.
