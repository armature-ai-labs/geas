# Benchmark log (13 to 16 Dec 2026)

The CPU-env benchmarks and the training-stack notes from before Geas GPU physics, moved here
from the README unchanged. Newer results: docs/gpu-physics-phase1.md, docs/gpu-training-env.md,
docs/geas-serve.md.

## Benchmarks B1 and B2 (Dec 2026)

Local, Mac-first RL training stack for Armature's microDuck-style biped (HD-1910 build).
Goal: train walking policies 100% on a MacBook, Rust where it pays off, every choice backed by a benchmark.

Snapshot from before training started (13 Dec 2026); training results are in docs/.

| On an M2 Max (12 threads) | Env steps/s |
|---|---:|
| B1 raw physics, Rust or Python thread pool | ~88k to 94k |
| **B2 full HD-1910 velocity task, Rust (`geas-core`)** | **~63k** |
| B2 same task, replica's own mjlab env on CPU (MuJoCo Warp) | ~460 |
| B2 same task, replica's env on an NVIDIA GPU | not measured here |

### Run the benchmark

You need: Xcode command line tools, Rust (`rustup`), `uv`. Then:

```bash
./scripts/run_b1.sh --quick   # about 30 s, checks everything works
./scripts/run_b1.sh           # full run, about 2 to 3 min. Plug in the laptop first.
```

The first build downloads a static MuJoCo 3.17.0 (hash-checked by `mujoco-rs`) and clones
Pollen's `microduck_rl` at a pinned commit for the robot model. Results go to
`results/<date>-<host>/` (`b1.jsonl`, `machine.json`, `summary.md`).

### What B1 measures

N copies of the robot, one shared compiled model. Every 50 Hz control tick each env gets the
stand pose plus random noise (a stand-in for a policy), then 4 physics steps of 5 ms.
Envs that fall or reach 20 s are reset. Three backends run the same workload:

| Backend | What it is |
|---|---|
| `mujoco-cpu-rust` | `crates/geas-bench`: mujoco-rs + rayon, one MjData per env, no Python |
| `mujoco-cpu-python-rollout` | `mujoco.rollout` with MuJoCo's C++ thread pool, numpy between ticks |
| `mujoco-cpu-python-loop` | Plain Python loop over envs (how most SB3 and gym setups run) |

Reported: env steps/s (50 Hz ticks, the number that matters for RL), physics steps/s, ms per tick.

### Run B2 (full env)

```bash
./scripts/run_b2.sh --quick   # builds, checks the Rust BAM actuator against Python BAM, short run
./scripts/run_b2.sh           # full run
```
What the env implements, the parity check against the replica, and the known gaps:
[docs/velocity-hd1910-spec.md](docs/velocity-hd1910-spec.md).

Reference run of the replica's own env on your Mac (needs its uv env in third_party):
`cd third_party/microduck-replica/software/training && uv run --frozen python ../../../../python/replica_reference.py --envs 256`

### Train (B3)

One-time setup of the replica's Python env (torch, rsl_rl 5.0.1), then train on this Mac:
```bash
cd third_party/microduck-replica && git sparse-checkout set software/training \
  && cd software/training && uv sync --frozen --python 3.12 && cd ../../..
./scripts/train_b3.sh --envs 4096 --iters 3000 --device mps     # logs + checkpoints in runs/
```
- `python/armature_gym.py`: the Rust env as an rsl_rl `VecEnv` over a C ABI (ctypes, zero-copy buffers).
- `python/train.py`: PPO with the replica's `MicroduckHD1910RlCfg` hyperparameters.
- `python/eval_policy.py <model_N.pt>`: runs the same policy in the Rust env and in the replica's own
  mjlab env; reports falls per env-minute, velocity tracking error, forward-speed ratio, reward.
- Curriculum: the replica's stages for action-rate weight, standing envs, head-pose ranges and CoM
  ranges are ported. Not yet ported: `head_pose_bias` (weight 0 until 14,400 env ticks).

Learner speed on the M2 Max (4096 envs, one PPO iteration = 98,304 steps):

| Learner device | Steps/s end to end | Learning time per iteration |
|---|---:|---:|
| MPS (Apple GPU) | ~51k | 0.45 s |
| CPU | ~29k | 1.9 s |

### Benchmark ladder

| # | Benchmark | Status |
|---|---|---|
| B1 | Raw physics steps/s vs envs and threads | this kit |
| B2 | Full env step: physics + BAM actuator + observations + rewards + resets + DR | done (policy inference not included) |
| B3 | Wall-clock to a walking policy (fixed eval, 3 seeds), Rust vs Python learner | first run in progress (MPS, Python learner) |
| B4 | Fidelity: B4-a BAM actuator vs Python BAM (done, exact); env parity vs replica (done, see spec); train-on-X / eval-elsewhere (with B3) | partly done |
| B5 | Sustained vs burst (30 min, thermals, battery vs power) | after B3 |
| B6 | Peak memory at 4096 envs | with B2 |
| B8 | Sim2real on the HD-1910 robot | when hardware is ready |

Candidate backends to add behind the same interface: MuJoCo-MLX-Cpp (Metal GPU), MotrixSim
(Rust CPU, licence to check), UniLab's runtime.

### Robot model

Default (`--robot=replica`): the MJCF in
[fanhao375/microduck-replica](https://github.com/fanhao375/microduck-replica) `software/training`,
the HD-1910 build Armature follows. 14 actuated joints. Sparse-cloned at a pinned commit.
Option `--robot=pollen`: Pollen's newer XL330 export (15 joints, collision hulls capped at 64 vertices).

What the replica gives us, and what it does not:
- Geometry, masses and inertias are Pollen's September 2026 export, not measured on a Feetech build.
- HD-1910 servo dynamics come from LuwuDynamics' `xgoduck_rl` BAM M6 file (`robot/hd1910/1910_m6.json`,
  Apache 2.0). It is borrowed, not identified by the replica project, and it is applied in Python by the
  mjlab actuator, not in the MJCF. Porting BAM M6 to Rust is part of the B2 work.
- Its training (`Mjlab-Velocity-Flat-MicroDuck-HD1910`) needs an NVIDIA GPU and has no validated
  walking policy yet.
- **Licence:** the meshes are CC BY-NC-SA 4.0 (non-commercial). The training code and the M6 params are
  Apache 2.0. For an Apache 2.0 Armature release we fetch the meshes, never vendor them, and replace them
  with Armature's own redesigned parts over time.

B1 throughput depends on the body tree and contacts, not on actuator gains.

### Six-run benchmark (13 to 14 Dec 2026)

Standard mjlab on an RTX PRO 6000 vs our Rust env on the same GPU box and on an M2 Max, both
motors. Rust env + GPU learner: 0.80 s per iteration vs 0.98 s for the standard pipeline; M2 Max:
2.0 to 2.1 s. Policy quality is comparable in the replica's own simulator. Full table:
[docs/six-run-benchmark.md](docs/six-run-benchmark.md).


## MuJoCo-MLX-Metal on our duck model (18 Dec 2026, M2 Max)

The Python MuJoCo-MLX package behind MuJoCo-MLX-Cpp's 73K steps/s headline
(arghyasur1991/MuJoCo-MLX) is no longer on GitHub, so that figure cannot be reproduced. Instead:
Tom-Michiels/MuJoCo-MLX-Metal (34e3ae3, Apache-2.0), a fused Metal fork that reports 7.43M microDuck
physics steps/s at 8,192 robots on an M4 Max (its own model, 2 ms timestep, 10 substeps). Built in
`bench/MuJoCo-MLX-Metal` against MLX 0.32.5 and MuJoCo 3.17 with a local patch (array member
initialisers and `fast::` names for this MLX, `.mjb` loading). Our training model as Geas simulates
it was written with `GEAS_SAVE_MODEL` (5 ms timestep, 10 Newton iterations, collision setup, servo
edits); its fused kernel needs the Euler integrator, so the copy uses Euler (identical here: no joint
damping, torque motors). Both from fallen robots, 4 physics substeps per control step:

| Robots | Geas (full_check, v4 step) | MuJoCo-MLX-Metal (fused) |
|---|---|---|
| 4,096 | 1.09M physics steps/s | 0.56M |
| 8,192 | 1.15M | 0.94M |
| 16,384 | 1.24M | 1.19M |

(Their run includes the 4 mesh-mesh self-collision pairs, which Geas runs in a separate kernel not
in this figure, about +8% in training; their bench flagged the runs as slightly contended.) On the
same Mac and model the two engines are level at 16,384 robots and Geas is about 2x faster at 4,096.
Their 7.43M figure is for different settings on an M4 Max. Without the fused path (any non-Euler
model) the same library runs about 6,000 steps/s.

Training step on Geas GPU physics (python/profile_step.py, MLX policy, 24-step rollout), same day:

| Robots | ms per control step | robot-steps per second |
|---|---|---|
| 4,096 | 24.9 | 164,000 |
| 8,192 | 41.0 | 200,000 |
| 16,384 | 64.2 | 255,000 |

The 17 Dec profile's 125 ms at 16,384 (a 2x slowdown) does not reproduce; it was most likely
measured while another GPU job ran. 16,384 robots is now the most efficient size (1.55x 4,096).
