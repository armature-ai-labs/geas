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

## Walking with 16,384 robots vs 4,096 (18 Dec 2026, M2 Max, GPU physics, seed 1)

runs/2026-12-18_walk_seed1_hd1910_16384_gpuphys (iterations 0-945; macOS ended the process at 945
with no error, so it was resumed from model_750 into ..._from750) vs
runs/2026-12-17_walk_seed1_hd1910_4096_gpuphys_selfcoll. Same config and learner (24 steps per robot
per iteration, 5 epochs). Iteration time: 3.3 s at 16,384 (collection about 1.6 s, learning about
1.7 s) vs 0.87 s at 4,096. Scored on CPU MuJoCo (gpu_replay.py --which cpu, 1,024 robots x 60 s,
curriculum at its final stage), falls at seeds 123 + 7:

| Checkpoint | Training time | Robot-steps | Falls | Forward ratio | Reward per tick |
|---|---|---|---|---|---|
| 4,096, iteration 3,000 | about 44 min | 295M | **63** | 0.680 | 0.161 |
| 16,384, iteration 500 | 31 min | 197M | 72,878 | 0.613 | 0.085 |
| 16,384, iteration 750 | 45 min | 295M | 1,753 | 0.638 | 0.127 |
| 16,384, iteration 1,000 | 59 min | 394M | 1,798 | 0.635 | 0.134 |
| 16,384, iteration 1,500 | 87 min | 590M | 201 | 0.710 | 0.158 |

At equal training time and equal samples (iteration 750 vs 3,000) the 16,384 run is far behind
(1,753 vs 63 falls); after twice the samples and time it is still worse on falls (201 vs 63), though
it walks a little faster (forward ratio 0.71 vs 0.68). Two reasons: the curriculum advances per step
of each robot, so 16,384 robots reach a given stage only after the same number of iterations (which
take 3.8x longer), and each iteration makes one policy update from 4x the data. More robots per
iteration pays only with a curriculum keyed to total samples and a larger learning rate or fewer
epochs; until then 4,096 robots (or 8,192) is the better setting on one Mac. (`geas eval` scores at
the checkpoint's own curriculum stage, so it is not comparable across these checkpoints.)

Fix (same day): the curriculum now advances per sample (robot-steps / 4,096) and minibatches scale
with the batch (16 at 16,384 robots, so each gradient step sees the same 24,576 samples).
runs/2026-12-18_walk_seed1_hd1910_16384_gpuphys_cursample (resumed from model_250 into ..._from250
after the job was ended with the remote session that started it; long jobs now start through
scripts/detach.py), same seed and settings otherwise, scored the same way:

| Checkpoint | Training time | Robot-steps | Falls | Forward ratio | Reward per tick |
|---|---|---|---|---|---|
| 4,096, iteration 3,000 | about 44 min | 295M | 63 | 0.680 | 0.161 |
| 16,384 fixed, iteration 375 | 21 min | 147M | 414 | 0.673 | 0.140 |
| 16,384 fixed, iteration 500 | 28 min | 197M | 97 | 0.691 | 0.155 |
| 16,384 fixed, iteration 750 | 44 min | 295M | **59** | 0.677 | 0.161 |

At equal time and data the two batch sizes now train equally well (59 vs 63 falls); before the fix
the 16,384 run had 1,753. Larger batches are no longer a penalty, but on one M2 Max they are not a
gain either, since throughput per robot-step is only 1.55x and each iteration is 3.8x longer.

Same day, with the GPU free: the desktop app's serve round trip test passes (SmolVLA); pi0 float32
two-camera chunk 685 ms (689 ms with the task padding dropped: no measurable gain), three cameras
about 950 ms.

## 19 Dec 2026: get-up (roll then kneel) on GPU physics, HD-1910

Run `runs/2026-12-18_standup-roll2_hd1910_4096_gpuphys` (`configs/hd1910-standup-roll2-gpu.toml`): 4,096 robots, 6,000 iterations, 9,615 s (2 h 40 min) on the M2 Max. Scored with `python/eval_standup.py`, 256 robots per start pose, 6 s.

| Checkpoint | Sim | Face down | Face up | Sitting | Standing |
|---|---|---|---|---|---|
| 6000 | Geas CPU env | 100%, 0.34 s | 100%, 0.42 s | 100%, 0.18 s | 100% |
| 6000 | MuJoCo replica | 100%, 0.34 s | 100%, 0.43 s | 100%, 0.19 s | 100% |
| 4500 | Geas CPU env | 100%, 0.32 s | 100%, 0.44 s | 100%, 0.18 s | 100% |

Self contact (64 robots x 20 s): 0.40% of robot-ticks, deepest 9.3 mm, mostly a hip against the other foot while rolling. The earlier CPU-physics get-up policy (model_14999) measures 0.31% and 9.3 mm on the same probe. Duck package: `model_6000-standup-roll2-duck.zip`.

## 19 Dec 2026: pi0.5 in Rust on ggml (geas-vla) against PyTorch

`lerobot/pi05_base` converted with QVAC's `convert_pi05_to_gguf.py`; same fixed inputs for both sides
(3 cameras 224x224 in [-1, 1], 64 of 200 token ids valid, unit Gaussian noise, 10 Euler steps,
seed 0). Reference: LeRobot 0.6.1 `PI05Pytorch`, float32 on CPU, prefix built with its own
`embed_prefix`. Checked with `python/geas_vla/pi05_parity.py diff` (cosine over every value).

| Stage | f16 GGUF (6.9 GB) | q_aggressive GGUF (3.9 GB) |
|---|---|---|
| Vision tower (3 x 256 x 2048) | 1.000000 | 0.999577 |
| Token embeddings | 1.000000 | 0.999972 |
| K cache, all 18 layers (worst layer) | 0.999999 (0.999998) | 0.993773 (0.987836) |
| V cache, all 18 layers | 0.999997 | 0.977005 |
| Velocity at the first step | 1.000000 | 0.999997 |
| Final 50 x 32 action chunk | **1.000000** (max abs 6.8e-4) | **0.999671** (max abs 2.9e-2) |

The port matches PyTorch at full precision. The compressed file's intermediate gaps come from its
Q5/Q8 weights; its final actions stay above 0.999, as QVAC reports for that profile.

Latency on the M2 Max, Metal, warm (mean of 6 calls):

| Cameras | f16 | q_aggressive | For comparison |
|---|---|---|---|
| 3 | 933 ms (vision 231, prefill 521, 10 steps 181) | 986 ms | |
| 2 | 675 ms | 636 ms | MLX pi0 fp32, 2 cameras: 685 ms |

One Rust binary and a model file; no Python at inference time.

## 26 Dec 2026: walking inside the real duck's limits (velocity-real), HD-1910, M2 Max

The `velocity` task lets a policy ask for joint angles the real duck cannot reach, and pays almost as much for ignoring
a slow command as for following it. `velocity-real` holds joint targets inside the limits of the duck's robot profile,
adds a sharper reward on speed averaged over a stride, and gives more slow commands. `velocity` is bit-identical to before.

16,384 robots, GPU physics, seed 1. Old: `velocity`, 1,500 iterations. A: the old policy trained on with `velocity-real`,
1,000 iterations more in three runs (250, 250, 500; the first of them before the extra slow commands were added). B: `velocity-real` from scratch, 2,000 iterations, 2 h.

Measured with `python/command_response.py --per 256 --seed 101` (CPU MuJoCo, end-of-curriculum randomisation, noise and
pushes, targets held inside the real limits, 1,920 robot-minutes each):

| Share of the asked speed reached | Old | A | B |
|---|---|---|---|
| Turn on the spot, 0.25 to 1 rad/s | 63% | 81% | 77% |
| Turn while walking | 91% | 99% | 102% |
| Forward and back, 0.1 to 0.4 m/s | 65% | 96% | 90% |
| Sideways, 0.15 and 0.3 m/s | 33% | 63% | 64% |
| Falls per robot-minute | 0.022 | 0.017 | 0.036 |

An average hides robots that do not move at all. Standing robots given one command, 128 each, seed 404; "stuck" is under
a fifth of the asked speed:

| Command | Old: reached / stuck | A: reached / stuck | B: reached / stuck |
|---|---|---|---|
| Turn 0.25 rad/s | 4% / 98% | 35% / 51% | 23% / 70% |
| Turn 0.5 rad/s | 51% / 36% | 77% / 5% | 84% / 2% |
| Turn 0.8 rad/s | 92% / 1% | 96% / 0% | 99% / 0% |
| Forward 0.1 m/s | 22% / 60% | 71% / 10% | 50% / 27% |
| Forward 0.2 m/s | 82% / 0% | 104% / 0% | 94% / 0% |
| Sideways 0.15 m/s | 21% / 50% | 79% / 0% | 79% / 0% |
| Sideways 0.3 m/s | 32% / 0% | 51% / 0% | 52% / 0% |

What is left:
- Very slow turns from standing are still ignored half the time. Sideways tops out near 0.15 m/s.
- A steps more and with larger joint moves than the old policy at the same command, because it goes faster: at forward
  0.2 m/s the targets change 3.8 degrees per tick against 3.3. At the same real speed they are about equal.
- The clamp is used, not avoided: hip roll targets are past the limit 2.6% of the time (old 1.1%), hip yaw 1.1%.
  A walks as well when nothing clamps them (`--task velocity`: 81 / 99 / 95 / 70%, 0.013 falls per minute).
- One seed. Nothing here has run on a real duck.

`python/transfer_check.py --task velocity-real` on A: PASS (1,024 episodes; falls 5 on CPU MuJoCo, 3 on Geas GPU
physics; falls in one engine only 2 / 0, p = 0.5).

## Two walking policies from two standing poses (1 Jan 2027)

`python/command_response.py --per 64` (1,600 robots, 18 s, CPU MuJoCo, HD-1910, randomisation and pushes on), each
policy in its own pose. ZeroPose v2 is Priyanka Gupta's, trained in try-microduck at 6a2afca (mjlab,
4,096 robots, 9,600 iterations); policy A is Geas's own (`velocity-real`, 26 Dec 2026).

| | ZeroPose v2 (`velocity-straight`) | Policy A (`velocity-real`) |
|---|---|---|
| Hip yaw when standing still, left and right | +9.1 and -12.2 degrees | -0.1 and +0.3 degrees |
| Within 3 degrees of a joint's stop | never | hip roll, up to 0.2% of the time |
| Hip yaw targets past the limit, left and right | 0.06% and 0.02% | 1.21% and 1.09% |
| Share of the asked speed: forward, sideways, turn on the spot | 74%, 24%, 95% | 97%, 63%, 79% |
| Falls per robot-minute, mixed commands, 3 seeds of 512 robots x 30 s | 0.10, 0.07, 0.10 | 0.02, 0.02, 0.04 |

ZeroPose v2 keeps its hips well away from their 30 degree stops, which is what it was retrained for. Simulation only.
It does not say which one walks better on a real duck: the simulated neck holds the bent-knee pose, the real one sagged.
