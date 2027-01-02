# Geas

Train, simulate and serve robot models on Apple silicon Macs, Linux and cloud GPUs.
Built by [Armature AI Labs](https://armatureailabs.com). Apache-2.0. Pronounced "gesh".

- **Geas GPU physics**: a MuJoCo-compatible rigid-body engine for the Apple GPU, written in Rust
  and Metal, checked against MuJoCo C, and as fast as the fastest MuJoCo port for Apple silicon.
- **Training**: batched MuJoCo environments in Rust, a PPO learner on MLX (Apple GPU) or PyTorch,
  servo models identified from real motors (BAM M6), and skills for the microDuck biped: walking
  and getting up.
- **Cloud GPUs**: the same runs on your own JarvisLabs account, with spot instances and resume.
- **Serving**: `geas serve` runs SmolVLA on the Apple GPU for LeRobot robot clients (SO-101 arms).
- **Geas for Mac**: a desktop app to start, watch, evaluate and deploy training runs.

## Status (December 2026, v0.1.3)

| | State |
|---|---|
| microDuck walking and get-up, trained on CPU MuJoCo on a Mac | works; exported to the HD-1910 duck's runtime |
| Training on Geas GPU physics | works, about 1.9x faster than CPU MuJoCo; a GPU-trained walking policy falls as often in MuJoCo as its CPU-trained pair (seed 1: 63 vs 60 falls in 2,048 robot-minutes) with slightly lower forward speed; hardware test pending ([details](docs/gpu-training-env.md)) |
| Geas GPU physics engine | MuJoCo 3.17 pipeline for the supported features ([list](docs/geas-gpu.md)); 22 checks against MuJoCo C |
| Cloud training (JarvisLabs) | works, on-demand and spot |
| `geas serve` (SmolVLA and pi0, LeRobot protocol) | preview: works with LeRobot's client and a simulated SO-101 (SmolVLA 134 ms, pi0 661 ms per two-camera chunk on an M2 Max), with joint speed and jump limits; not yet run on a real arm; Serve screen in the desktop app |
| Desktop app | macOS (Apple silicon), signed and notarised: runs, training, deploy to the duck, Serve |
| Linux | CLI and CPU physics; no desktop app yet. Windows: not yet |

## Install

With Homebrew (macOS Apple silicon, Linux x86-64):

```bash
brew trust armature-ai-labs/tap
brew install armature-ai-labs/tap/geas && geas init      # CLI, then your workspace in ~/geas
brew install --cask armature-ai-labs/tap/geas            # desktop app (signed and notarised)
```

Or download the Mac app and the workspace bundle for your platform from
[Releases](https://github.com/armature-ai-labs/geas/releases), then follow
[docs/install.md](docs/install.md). In short:

```bash
tar -xzf geas-<version>-macos-arm64.tar.gz && cd geas-<version>-macos-arm64
scripts/setup.sh                      # robot models, Python environments, geas doctor
target/release/geas validate          # servo models, every task, GPU physics vs MuJoCo C
```

The crates are on crates.io (`geas-gpu`, `geas-core`, `geas-cli`); `cargo install geas-cli` gives
the `geas` command, which runs inside a Geas workspace.

## Quick start from source (Mac)

```bash
git clone https://github.com/armature-ai-labs/geas && cd geas
cargo build --release --workspace     # first build downloads a hash-checked MuJoCo 3.17.0
scripts/setup.sh                      # robot models (pinned microDuck replica), MLX and PyTorch envs

./target/release/geas doctor                                  # check the setup
./target/release/geas validate                                # servo models, tasks, GPU physics checks
./target/release/geas train configs/hd1910-walk.toml          # about 90 min on an M2 Max (CPU MuJoCo)
./target/release/geas train configs/hd1910-walk-gpu.toml      # about 45 min on Geas GPU physics
./target/release/geas new slow-walk --from velocity-real      # your own task in projects/slow-walk
./target/release/geas runs                                    # progress of recent runs
./target/release/geas eval runs/<run>/model_3000.pt --replica # scores + replay.mp4
./target/release/geas export runs/<run>/model_3000.pt --duck  # package for the HD-1910 duck
./target/release/geas train configs/hd1910-walk.toml --cloud jarvislabs --spot   # on a cloud GPU
./target/release/geas serve --model <smolvla checkpoint>      # policy server for LeRobot clients
```

Run configs live in `configs/` (TOML, a `[train]` table); any field can be overridden with a flag,
for example `geas train configs/hd1910-walk.toml --iters 500 --seed 7`. Each run writes the resolved
config, the exact command and the workspace commit to `<run>/geas.toml`.

| Crate | What it is |
|---|---|
| `geas-core` | batched CPU MuJoCo envs, BAM M6 servo models, tasks, C ABI (`libgeas_core`) |
| `geas-cli` | the `geas` command |
| `geas-gpu` | Geas GPU physics: MuJoCo-compatible step as Metal kernels generated per robot model |
| `geas-bench` | raw physics throughput benchmark (not published) |

## What's in this repo

| Folder | What it is |
|---|---|
| `crates/` | Geas itself: GPU physics, training, the CLI, `geas serve` and the robot models in Rust on ggml |
| `apps/geas/` | The Geas desktop app, built from Armature Studio (moved here with its history on 20 Dec 2026): robots, calibration and stopping, training, runs, deploying and serving, model routing; Mac, Windows and Linux |
| `commutator/` | [Commutator](commutator/README.md), the model router: which model handles each robot request, where it runs and what it falls back to. Its own Cargo workspace (moved here with its history on 20 Dec 2026) |
| `memory/` | [geas-memory](memory/README.md), a robot's memory of what it saw, where and when, in files you own. Uses nothing else of Geas, so it can be used on its own. `geas memory` uses it ([docs/memory.md](docs/memory.md)). Early: not in the app or a release yet. Its own Cargo workspace |

## Docs

| Topic | Doc |
|---|---|
| Install from a release | [docs/install.md](docs/install.md) |
| GPU physics: features, switches, settings | [docs/geas-gpu.md](docs/geas-gpu.md) |
| GPU physics: design and every measurement | [docs/gpu-physics-phase1.md](docs/gpu-physics-phase1.md) |
| Training on GPU physics, results, training profile | [docs/gpu-training-env.md](docs/gpu-training-env.md) |
| Task files: teach a robot something new without Rust | [docs/task-files.md](docs/task-files.md) |
| Cloud training (JarvisLabs) | [docs/cloud-training.md](docs/cloud-training.md) |
| `geas serve` | [docs/geas-serve.md](docs/geas-serve.md) |
| MLX learner | [docs/mlx-learner.md](docs/mlx-learner.md) |
| Deploying to the HD-1910 duck | [docs/duck-deploy.md](docs/duck-deploy.md) |
| Driving a duck, and what stops it by itself | [docs/drive-a-duck.md](docs/drive-a-duck.md) |
| A duck's electronics in 3D | [docs/duck-electronics.md](docs/duck-electronics.md) |
| Walking task spec and parity with the replica | [docs/velocity-hd1910-spec.md](docs/velocity-hd1910-spec.md) |
| CPU benchmarks and the six-run comparison | [docs/benchmark-log.md](docs/benchmark-log.md), [docs/six-run-benchmark.md](docs/six-run-benchmark.md) |
| GPU physics vs MuJoCo: neighbour and paired transfer checks (`geas transfer`) | [docs/physics-agreement-checks.md](docs/physics-agreement-checks.md) |
| `geas mcp`: let an AI agent operate simulated robots | [docs/geas-mcp.md](docs/geas-mcp.md) |
| Robot profiles: what each robot is and its limits, for people and AI agents | [docs/robot-profiles.md](docs/robot-profiles.md) |
| Releasing | [docs/releasing.md](docs/releasing.md), [CHANGELOG.md](CHANGELOG.md) |
| Contributing and the CLA | [CONTRIBUTING.md](CONTRIBUTING.md), [CLA.md](CLA.md), [CLA-corporate.md](CLA-corporate.md) |

## Robot model

The microDuck model, its HD-1910 servo parameters and the PyTorch tools come from
[fanhao375/microduck-replica](https://github.com/fanhao375/microduck-replica) at a pinned commit,
fetched by `scripts/setup.sh` into `third_party/` (never vendored: its meshes are Pollen Robotics',
CC BY-NC-SA 4.0, non-commercial). Armature is replacing them with its own redesigned parts.

## Geas GPU physics (Apple silicon)

Rust generates a Metal compute kernel for each robot model; one SIMD group (32 lanes) steps one
world; the step is two kernels per substep (kinematics, collisions and constraint rows, then the
Newton solver and integration). It implements MuJoCo 3.17's pipeline for the supported features
(free and hinge joints, joint actuators, primitive and convex-mesh contacts, pyramidal friction,
joint limits, dof friction, Newton solver, Euler and implicitfast) and is checked against MuJoCo C
on random states by `geas validate` (22 GPU checks).

Humanoid (MuJoCo's, 27 dofs), 16,384 worlds, 400 steps from the default pose, M2 Max, steps/s:

| Engine | Steps/s |
|---|---:|
| Geas GPU physics | 2.49M to 2.51M |
| lucidrains mujoco_warp, Metal/MLX backend (v4) | 2.54M to 2.55M |
| MuJoCo C, 12 CPU threads | about 0.33M |

The default solver start is MuJoCo Warp's (start from the warmstart acceleration); MuJoCo C's
(best of warmstart and unconstrained acceleration) is `--mjc-start` / `GEAS_MJW=0`. Reproduce:

```bash
cargo build --release
H=crates/geas-gpu/models/humanoid.xml
GEAS_SPEED_START=default GEAS_CMAX=16 ./target/release/full_check --model $H --variant raw --z 0.1,1.3 --check 256 --worlds 16384
./target/release/full_check --variant geas --check 512 --worlds 1024     # microDuck vs MuJoCo C
```

The microDuck walking env can run its physics on the GPU (`BatchEnv::enable_gpu`, `ae_enable_gpu`);
a walking policy trained on CPU MuJoCo walks the same there (`python/gpu_replay.py`,
[docs/gpu-training-env.md](docs/gpu-training-env.md)). Supported features, switches and settings:
[docs/geas-gpu.md](docs/geas-gpu.md). Design notes and every measurement:
[docs/gpu-physics-phase1.md](docs/gpu-physics-phase1.md).

## Contributing

Contributions are welcome. Everyone, including members and owners of armature-ai-labs, signs the
[Contributor License Agreement](CLA.md) once on their first pull request before it can merge; see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

Apache License 2.0 ([LICENSE](LICENSE)). Geas re-implements MuJoCo algorithms and follows several
MuJoCo Warp designs, ports Rhoban's BAM actuator models and the microduck-replica task
configuration, all Apache 2.0; attributions are in [NOTICE](NOTICE). The microDuck meshes
(Pollen Robotics, CC BY-NC-SA 4.0, non-commercial) are fetched into `third_party/`, never vendored.
