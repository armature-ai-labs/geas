# Changelog

All notable changes to Geas (the `geas` CLI, the crates and the Geas desktop app). One version
covers all of them. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions:
[SemVer](https://semver.org/). Releases: https://github.com/armature-ai-labs/geas/releases
(how to cut one: docs/releasing.md).

## [Unreleased]

### Added
- A microDuck's own screens, in Geas: open the duck and it connects, with its pose, battery, servos and balance sensor live.
  See which walk it uses, change it or add one from a file. E-STOP goes straight to the duck, without its Studio window, and says "let go" only after the duck has read its 15
  servos back; if a connection hangs, it goes over a second one. Letting go of a button, leaving the page, closing Geas or
  losing the Wi-Fi stops the walk. Ducks with a password work: Geas passes it on and keeps only the sign-in, until it
  closes. The duck's Studio program still decides what is allowed. Servo setup, the balance sensor, Wi-Fi, the gamepad, chat
  and the duck's logs are still on its own pages, under Settings. Tested against the duck's real Studio with a simulated
  control program, not on a real duck yet.
- Commands for a duck, each one press or one key: Stand up, Balance, Walk 2 or 10 s, Back, Turn left or right, Legs straight,
  Motors off, and the arrow keys to drive. After its steps the duck goes on balancing, with no time limit, ready for the next
  one. Sit down is refused for walks that stand with straight legs.
- An automatic stop that runs on the duck itself, 50 times a second. Geas sends it over ssh and installs nothing; without it
  Geas does not stand a duck up or walk it. Its limits come from simulated falls, so that it stays out of the way of ordinary
  work: motors off when the duck really falls (30° of lean), at 65 °C, or when its servo readings go; a request for hands and 15
  seconds before the motors go off for a servo at 55 °C, a jammed servo or an empty battery. It refuses to start with a low
  battery, a loose servo cable, folded legs or a hot servo. See docs/drive-a-duck.md.
- Starting position: Geas shows whether the duck is sitting, neutral or standing, and leads from there to standing. A duck
  that was switched on with folded legs thinks it is sitting; Geas notices, and restarts its control program once the legs
  are straight.
- Electronics, a page of its own for each duck: a 3D drawing of the whole duck's wiring and of every board, to turn and take
  apart. Click a part to see what it does, how it fails and where to measure; follow battery power, 5 V, the servo signal
  or any other wire through the duck and along the HAT's real copper; go through a list of checks for nine usual faults;
  find any part by its printed name. With a duck connected, its servos show their volts, heat and work, and the page says
  how many volts are lost on the way to the head. It works without a duck too. See docs/duck-electronics.md.
- Voltage, motor current and drive of each servo, as the servos report them.
- Builds between releases have their own version, such as 0.3.0-dev.64, in the sidebar, About and Finder.
  `scripts/mac-app.sh` builds, signs and installs one in place of the Geas before it. See docs/releasing.md.
- If macOS keeps Geas off the local network, Geas says so and where to allow it, instead of "check the duck is on".
- Build a duck, in the app: from a box of parts to the check before a first walk. A battery check first, because the two
  batteries (NP-F550, or a pack of two 18650 cells) are wired differently; then the parts list, 35 steps with a turnable
  sketch, and a power test. Wiring steps wait for a right reading on your meter. Before the walk, Geas reads from the duck
  which servos answer, its balance sensor and its battery, and sends it no commands: the walk starts on the duck's own
  page. The original manual, 3D model and videos are not in Geas; it links to their authors. See docs/build-a-duck.md.
- Operate: type to a simulated microDuck, in the app or with `geas operate` in a terminal. A language model on this
  computer (Ollama, LM Studio, or any server with OpenAI's chat format) or in the cloud with your own key
  (Anthropic, OpenAI, Google, OpenRouter) picks from seven skills; Geas runs each one, measures what really
  happened and shows it. "Stop" needs no model, an emergency stop holds until a person clears it, and a note is
  kept only after a yes. If a cloud model cannot be reached, a local one can take over. `geas operate --test` gives
  a model 20 requests and judges where the duck ends up. Simulated duck only. See docs/operate.md.
- Geas's own language-model engine, `geas-llm`: put a Qwen3.5 model file (.gguf) in the workspace's `models/` folder and
  Operate runs it, with no Ollama or other program. In Rust on ggml. It gives the same predictions as the original model
  in PyTorch, keeps every skill call in a valid form, and reads only what is new in a conversation. Qwen3.5 text models
  only. Results and limits: docs/operate.md.
- The storage part of a robot memory, `geas-memory` (folder `memory/`): moments with a time, a place, a picture, text and a
  vector, kept as Lance files that Python can read, or as plain files. A crash loses nothing that was stored, and what is
  forgotten is gone from its files. A Rust library and a small program for any language; it uses nothing else of Geas.
  Used by `geas memory`, not by the app or `geas operate` yet, and not in the release files. See memory/README.md.
- `geas memory`: bring in a recording and ask when and where something was seen (`geas memory recall "a teddy bear" --in
  my-memory`, also `--first` and `--last`). It finds the likeliest pictures by words, opens each and looks before it says
  yes, and otherwise says that it does not remember seeing one. When it is not very sure it says "I may have seen".
  `geas memory ask "What colour was the sofa?"` takes whole questions; a count is only given if two pictures agree.
  `geas memory map` reads what is in the pictures and `geas memory things` lists it: what stood where, and when it was first
  and last seen. With that, `ask` also counts over a whole walk ("How many robots did you see?") and says where a thing
  was, not only where the robot was. On your computer only. Early: no robot fills a memory by itself yet. See docs/memory.md.
- `geas-llm` sees: Qwen3.5's picture part (`--eyes`, a GGUF `mmproj` file or the original model file) takes pictures in a
  chat and answers how sure it is that something is in one (`/v1/look`). With SigLIP2 beside it (`--find`) it turns words
  and pictures into numbers that can be compared (`/v1/vectors`). Both checked against the originals in PyTorch.
- Operate can show a plan before anything moves: a list of steps you can change, reorder, run, stop and save. A plan runs
  without a language model, every step is measured, and it stops at the first that does not work out. Then you can
  repeat or skip that step, start over, or have the rest planned another way (twice at most). `geas operate --plan
  <name> --repeat 20` tells how often a saved plan works. See docs/operate.md.
- Operate answers in the language of the person: Geas names it to the model by the letters used (Hindi, Kannada, Tamil,
  Telugu and others). Small models otherwise answer in English, or stay in the language they began in.
- Walking from a straight-legged stand: task `velocity-straight`, and the setting `start.straight_legs` for your
  own tasks. Every joint stands at zero, as in try-microduck's ZeroPose policies, because a real duck's neck sags
  in the bent-knee pose. The duck package, `geas mcp` and the checks take the pose from the policy's task. The
  other tasks are unchanged to the bit, and tasks saved by earlier runs still load. No policy trained in Geas with
  it yet; a ZeroPose policy walks in Geas as it should. See docs/task-files.md.
- `python/command_response.py` also shows how the hips stand when asked to stand still, and how often a joint
  leans on its stop.
- A duck's page has a Computer tab: whether the duck's own computer keeps up with its 50 steps a second,
  its late steps, heat and heat slow-downs, over 1 or 10 minutes. It only reads what the duck's Studio
  already sends to an open page. See docs/duck-computer.md. Tried with a simulated duck only so far.
- Task files: what a robot learns is now a TOML file instead of Rust code. `geas new <name> --from <task>` makes
  a project, `geas tasks` lists, prints (every setting explained) and checks tasks, and `geas train` takes one
  by name, folder or file. Settings that change during training are in the file too. Every run keeps its whole
  task. The app's Train screen lists your own tasks. The six built-in tasks give the same results as before, to
  the bit. See docs/task-files.md.
- SO-101 arms in the app: found on USB, read 50 times a second, stopped by Stop all, and calibrated by
  moving each joint by hand from end to end. The calibration is kept with the arm on this computer and
  nothing is written to the servos. An arm that is not calibrated does not move; one that is stays inside
  its measured range and its profile's speed, and stops where it is when a joint is blocked. A
  stopped arm comes down slowly under its own weight before torque goes off, instead of dropping; a
  second stop cuts the power at once. See docs/so101-arm.md. Tried on simulated arms only so far.
- Measure an SO-101: each joint swings slowly, and Geas fits how its servo sticks, lags and sags and says
  how much closer to the real joint that is than a perfect servo. `geas_robot::servo` has the fit and a
  simulated joint that uses it.
- Task `velocity-real` (configs/hd1910-walk-real.toml): walking with joint targets held inside the real
  duck's limits and a reward that makes slow commands count. Trained on from the 16,384-robot policy it
  reaches 96% of the asked forward speed (was 65%), 81% turning on the spot (63%) and 63% sideways
  (33%), with no more falls. Simulation only. `velocity` is unchanged to the bit. See docs/benchmark-log.md.
- `python/command_response.py`: how fast a walking policy really goes for each command, how many robots
  ignore it, and how often its joint targets are past the real limits.
- `geas mcp`: an MCP server that lets an AI agent operate simulated robots. The microDuck walks in
  MuJoCo physics with your trained policy; the SO-101 moves its joints. Requests outside a robot's
  profile are refused, a stop acts during a move and latches, and no real robot can be reached.
  See docs/geas-mcp.md.
- `geas-robot` checks commands and joint targets against a profile's limits; `geas-core` runs a trained
  walking policy without Python (`policy`, `duck`).
- Robot profiles: `geas robots` lists the robots Geas knows and `geas robots show <id>` prints what an
  AI agent is told about one (guide, limits, commands, safety). Built in: microDuck and SO-101. Add
  your own in a workspace's `robots/` folder and check it with `geas robots check`. New crate
  `geas-robot`. See docs/robot-profiles.md.
- `geas transfer <model.npz>`: a paired transfer check. One walking policy plays the same episodes
  (start states, commands, pushes, noise) on CPU MuJoCo and on Geas GPU physics, beside a control
  run with a 1e-6 m/s nudge, and fails when falls in one engine only split lopsidedly (McNemar's
  test, p < 0.01). Fails the known-bad no-self-collision case (26 / 3), passes the others.
  See docs/physics-agreement-checks.md.
- `geas validate` checks that a world's GPU result has the same bits whatever the other worlds hold
  (`neighbour_check`).
- Contributor License Agreement: everyone, maintainers included, signs [CLA.md](CLA.md) once on
  their first pull request, by comment. `main` now only changes through pull requests with the
  `CLA` check passing, with no bypass. See [CONTRIBUTING.md](CONTRIBUTING.md).

### Changed
- Without `--policy`, `geas operate` and `geas mcp` take the newest walking policy that was packed for a duck, and only
  without any the newest run. Before, a later experiment could take the place of the policy you chose.
- The app's local service is now Rust and part of the app itself, instead of a second program in Python. Same
  screens, same saved devices, settings and log. It ends with the app, also when the app is forced to close (the
  Python one kept running). The Models page and Stop all no longer go over HTTP inside the app.
- The simulated duck in `geas mcp` holds its joint targets inside the same limits as the real one.
- CPU and GPU replays with the same seed are now pairable: a fixed command delay no longer draws
  from the env's random stream (`ae_set_fixed_act_delay`, `ae_reseed`). Training, which uses a
  delay range, is unchanged.

## [0.2.0] - 2026-12-20

### Changed
- MLX training scales with the number of robots: the curriculum advances per sample (robot-steps /
  4,096) and minibatches grow with the batch (4 per 4,096 robots), so each gradient step sees the
  same amount of data. 4,096-robot runs are unchanged. Walking with 16,384 robots now matches 4,096
  at equal time and data (59 vs 63 falls on CPU MuJoCo; before: 1,753). `--curriculum-envs 0` and
  `--minibatches N` in python/mlx_ppo.py restore the old behaviour.

### Added
- The Geas desktop app is now the app in `apps/geas` (built from Armature Studio), with Train, Runs,
  Deploy and Serve moved in from the first Geas app, which is removed. It follows Geas's version,
  checks this repo's releases for updates, and shows this changelog under Settings > About. Releases
  build it for macOS (signed and notarised), Windows and Linux.
- Armature Studio moved into this repo as `apps/geas`, and Commutator as `commutator/`, both with their full
  git history. The app's core now uses Commutator by path instead of a pinned git commit. Their CI runs here
  (`.github/workflows/app.yml`, `commutator.yml`, and the weekly `commutator-parity.yml`). The old repos are
  archived with a note pointing here. Studio's installed copies keep checking its old releases page until the
  first Geas app release.
- `geas serve` runs pi0.5 (LeRobot `pi05` checkpoints) through geas-vla, via the Python module
  built by scripts/build-native.sh (setup.sh --serve builds it from a source checkout). Prompt tokens
  match LeRobot's pi0.5 preprocessor; 591 ms median per 50-action chunk with two cameras on an M2 Max,
  598 ms as the client sees it. The model file is a GGUF next to the checkpoint (`<ckpt>/gguf`,
  `../gguf`) or `GEAS_PI05_GGUF`. The desktop app's Serve screen lists pi0.5 checkpoints that have one.
- crates/geas-vla: pi0.5 in Rust on ggml, following QVAC's vla-ggml (Apache-2.0). Matches LeRobot's
  PyTorch pi0.5 at every stage (final actions cosine 1.000000 at f16); 675 ms per action chunk with 2
  cameras on an M2 Max (Metal). `pi05_check` and python/geas_vla/pi05_parity.py run the comparison.
- crates/geas-ggml-sys: Rust bindings to ggml 1.3.0 (MIT, pinned as a git submodule), built from
  source with Metal on macOS and optional CUDA or Vulkan. The base for `geas-vla`, robot models
  (pi0.5, SmolVLA, GR00T N1.7, MolmoAct2, Diffusion Policy) written in Rust on ggml. Every ggml call
  those models need is bound. Clone with `--recurse-submodules`, or run `git submodule update --init`.
- scripts/detach.py: start a long job in its own session, so closing the shell or remote session
  that started it does not end it.

### Known limits
- The Windows app is not code-signed yet (More info, then Run anyway). On Windows the app covers robots,
  model routing and logs; training and serving need the `geas` CLI, on macOS or Linux.
- The app teaches the duck in simulation; SO-101 arms (connect, calibrate, teleop, record demos,
  fine-tune) come next.
- Walking and getting up trained on Geas GPU physics have not been tested on the real duck yet.
- pi0.5 in `geas serve` needs a source checkout (scripts/build-native.sh builds its module).

## [0.1.3] - 2026-12-18

### Added
- Homebrew: `brew install armature-ai-labs/tap/geas` (CLI) and `brew install --cask
  armature-ai-labs/tap/geas` (app); `scripts/update-tap.sh` points the tap at a release.
- `geas init [folder]`: creates a workspace you can write to (default ~/geas) from the one geas was
  installed with, then runs its setup. geas now also finds ~/geas from any folder.

### Fixed
- geas run through a symlink (as Homebrew installs it) looked for libgeas_core and the check
  binaries next to the symlink, so `geas doctor` and `geas validate` failed.

## [0.1.2] - 2026-12-18

### Changed
- The Mac app and the macOS `geas` and `libgeas_core.dylib` are signed with a Developer ID and
  notarised by Apple (the app's ticket is stapled), so macOS opens them without the Privacy &
  Security step. Notarisation uses an App Store Connect API key (`scripts/set-apple-api-key.sh`).

### Added
- `geas serve` safety limits (on by default): joint speed (180 deg/s body, 200 %/s gripper), first-step
  jump from the observed position (20), optional per-joint ranges (`--limits` JSON), counted in the
  status and latency log; `--hold-file` holds the arm at its observed position. Desktop app: limits in
  Serve setup, a Hold the arm button, and the robot client command sets the arm's own
  `max_relative_target` as a second layer.
- `geas serve` runs pi0 (preview): MLX port of LeRobot 0.6.1's pi0, checked stage by stage against
  its PyTorch model (final chunk within 5e-6 in float32), 661 ms per two-camera chunk on an M2 Max;
  `python -m geas_vla.pi0_check`. `--dtype` now defaults per model (SmolVLA float16, pi0 float32).
  Desktop app: pi0 checkpoints appear in Serve with their own precision cards (fp32 recommended),
  latency target (800 ms) and robot client command (`--policy_type=pi0 --chunk_size_threshold=0.7`);
  the simulated arm test works with pi0. The task's padding tokens are dropped (same actions).
- Release workflow signs and notarises the macOS `geas` and `libgeas_core.dylib` when the Apple
  secrets exist; `scripts/set-apple-secrets.sh` sets the six secrets with hidden prompts.
- Training on several Macs: `geas train --hosts a,b [--sync exact|light]` (or `--procs N` on one Mac)
  runs one trainer per Mac with MLX's ring backend; `geas cluster check` checks the Macs and measures
  the link (docs/multi-mac.md).
- `GEAS_SAVE_MODEL=<file.mjb>` writes the model exactly as Geas simulates it (for benchmarks).
- Desktop app: the `lerobot-record` command for recording demonstrations with the leader arm
  (fine-tuning data is recorded on the arm's computer at the full control rate; LeRobot's robot client
  sends the server a frame only about once a second).

### Fixed
- Desktop app: camera names typed for one model no longer leak into another model's server.
- Desktop app: Runs and run detail reload when the window comes back to the front (macOS slows a
  background app's timers, so a run's progress could show minutes-old numbers).

## [0.1.1] - 2026-12-18

### Added
- Desktop app: **Serve** screen for `geas serve` (preview). Pick a SmolVLA checkpoint, precision,
  control rate, port and camera mapping; start and stop the server; watch robot connection, model
  time, round trip, chunks and frames skipped live; copy the exact LeRobot robot client command;
  test with a simulated SO-101 arm.
- `geas serve --rename robot_camera=model_input,...` (LeRobot 0.6.1's client sends no rename map),
  `--status-file`; `python -m geas_vla.serve_sim` (a simulated SO-101 client).

### Fixed
- `geas serve` now stops on Ctrl-C and SIGTERM (gRPC's wait blocked the signal) and shares one
  loaded model between clients that name it by folder, Hugging Face id or path.
- Desktop app: a port taken on IPv6 only (Docker Desktop holds 8080 that way) is no longer offered
  as free; Stop serving also stops the simulated arm, which now gives up after 10 s instead of
  hanging; finished server, simulated-arm and training processes are reaped (they showed as still
  running); the latency tiles no longer collapse in short windows; the page repaints when the window
  comes back to the front.
- `geas validate`: the reward-sensor and GPU servo checks now skip, like the other GPU checks, when GPU physics
  cannot start (GitHub's Mac runners have a virtual GPU), and a failing check prints its error output.

## [0.1.0] - 2026-12-17

First public release. Everything below is new.

### Training (CLI)
- `geas train | eval | export | validate | runs | doctor` over TOML run configs (`configs/`), with
  the resolved config, command and commit written to each run folder.
- microDuck skills on HD-1910 and XL330 servos: walking (velocity commands), get-up variants.
- MLX PPO learner on the Apple GPU (default on macOS); PyTorch (rsl_rl) on MPS or CUDA.
- `geas export --duck`: single-file ONNX package for the Armature Duck 2.0 Studio.

### Geas GPU physics (Apple silicon)
- MuJoCo 3.17-compatible step as Metal kernels generated per robot: free and hinge joints, joint
  actuators, primitive and convex-mesh contacts incl. mesh-mesh self collisions (nativeccd), pyramidal
  friction, joint limits, dof friction, Newton solver, Euler and implicitfast.
- Within 2% of the fastest MuJoCo port for Apple silicon on MuJoCo's humanoid; checked against
  MuJoCo C on random states by `geas validate` (22 GPU checks).
- `geas train --physics gpu`: duck env with physics, BAM servo model, reward sensors and per-robot
  body randomisation on the GPU; HD-1910 walking trains in 45 min vs 86 on CPU MuJoCo.

### Cloud GPUs
- `geas train --cloud jarvislabs` on your own JarvisLabs account (token stays with JarvisLabs' CLI):
  create, upload, train on CUDA, stream progress, download, destroy.
- `--spot` (about a third cheaper) with checkpoints copied back as they are written and automatic
  resume on a new instance if a spot instance is taken back; `--resume` with `--cloud`.
- `geas cloud login | status | gpus | destroy`.

### Serving
- `geas serve`: SmolVLA on MLX behind LeRobot 0.6.1's async-inference gRPC service, so LeRobot robot
  clients (SO-101) connect unchanged. Localhost only unless `--allow-remote`. Two-camera inference
  128 ms (134 ms round trip) on an M2 Max in fp16.

### Desktop app (Geas for Mac)
- Runs, run detail with live reward curve and replay video, new run (this Mac or JarvisLabs,
  on-demand or spot), evaluate, deploy to the duck.
- Choose the workspace in the app (Setup); the version is shown in the sidebar.

### Known limits
- The desktop app is macOS (Apple silicon) only and ad-hoc signed unless the release was built with
  a Developer ID: allow it once in System Settings > Privacy & Security.
- Walking trained from scratch on Geas GPU physics matches CPU MuJoCo training in simulation
  (seed 1: as many falls as its CPU-trained pair, forward speed 68% vs 74% of the command); it has
  not been tested on the real duck yet, where the CPU-trained policy is the one in use.
- Linux has the CLI and CPU physics only; no Windows builds yet.

[Unreleased]: https://github.com/armature-ai-labs/geas/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/armature-ai-labs/geas/compare/v0.1.3...v0.2.0
[0.1.3]: https://github.com/armature-ai-labs/geas/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/armature-ai-labs/geas/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/armature-ai-labs/geas/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/armature-ai-labs/geas/releases/tag/v0.1.0
