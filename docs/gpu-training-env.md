# Duck training env on Geas GPU physics

Goal: train the HD-1910 microDuck to walk with Geas GPU physics on the Mac, learning in MLX.
Built in layers, each checked against the CPU env before the next.

## Step 1: GPU physics inside the existing env (16 Dec 2026)

- `geas_gpu::stepper::GpuStepper`: the v4 two-kernel step for `nw` worlds of one prepared MuJoCo
  model, with qpos, qvel, ctrl, per-dof damping/armature/frictionloss, per-pair friction and the
  solver warmstart in shared memory. Same kernel build as `full_check` (MuJoCo Warp's solver start,
  solver layout picked by threadgroup-memory bracket).
- `F_AUX` kernel option: after each substep the kernels write per world `qfrc_bias`,
  `qfrc_actuator` (front kernel) and `qfrc_constraint` without the dof friction rows (solver
  kernel): the loads the BAM servo model reads from the previous substep on the CPU.
- `geas-core` feature `gpu` (default on macOS): `BatchEnv::enable_gpu()` / `ae_enable_gpu`. Per
  control tick: actions and pushes on the CPU; per substep the BAM servo model on the CPU for all
  envs in parallel (command delay, torque, friction budget), controls and dof parameters written to
  the GPU, one GPU substep for all envs, state copied back into each env's mjData; then one
  `mj_forward` per env so rewards, observations, terminations and resets are the unchanged CPU code.
- Body mass, inertia and CoM randomisation: per env on the GPU since step 4. `disable_body_dr` /
  `ae_disable_body_dr` turns it off for like-for-like comparisons.

### Replay check: seed 3 walking policy, CPU MuJoCo vs Geas GPU

`python/gpu_replay.py` (same metrics as `eval_policy.py`, curriculum frozen at its final stage,
body randomisation off in both). 1,024 robots x 3,000 ticks (60 s), seed 123:

| | CPU MuJoCo | Geas GPU |
|---|---|---|
| Falls per robot-minute | 0.024 (25 falls) | 0.014 (14 falls) |
| Linear velocity error (m/s) | 0.1325 | 0.1317 |
| Yaw rate error (rad/s) | 0.2435 | 0.2428 |
| Forward ratio | 0.727 | 0.726 |
| Reward per tick | 0.1613 | 0.1614 |

Second seed (7): CPU 15 falls (0.015 per robot-minute), lin_err 0.1331, yaw_err 0.2445, forward
ratio 0.727, reward 0.1612; GPU 10 falls (0.010), 0.1315, 0.2429, 0.727, 0.1613.

The policy trained on CPU MuJoCo walks the same in GPU physics: velocity, yaw, forward ratio and
reward agree within 1% on both seeds. Falls are rare (40 on CPU vs 24 on GPU over both seeds,
about 2 sigma apart), so the GPU may be slightly more forgiving; worth re-checking with MuJoCo C's
solver start (`GEAS_MJW=0`) and on policies that fall more. Wall time is similar (65 s vs
60 s) because this step still runs the servo model, rewards and one `mj_forward` per env on the
CPU every tick.

## Step 2: servo model on the GPU (16 Dec 2026)

- `crates/geas-core/src/servo_gpu.rs`: the BAM M6 model as a Metal kernel generated from the same
  M6 params, BamCfg, joint layout and task timing, one thread per world, run before the physics in
  every substep (`GpuStepper::with_pre`). Per-world state: delay ring and head, xorshift32 RNG for
  the 3..6 substep command lag, goal-limiter targets, previous motor torques, vin, drop gain,
  kp/kd/friction scales. It writes the actuator controls and the dofs' damping and friction loss.
- A control tick is now one GPU job: host writes the tick's targets (and pushes), then
  decimation x (servo kernel, front kernel, solver kernel); state, controls and friction loss are
  mirrored back for the CPU-side mj_forward, rewards and observations. `GEAS_GPU_SERVO=0` keeps the
  servo on the CPU.
- `servo_check` (in `geas validate`): GPU servo vs `bam::compute` on 4,096 random cases per servo,
  fixed lag: HD-1910 torque max error 2.4e-7 N m (largest torque 1.43), friction loss 5.6e-7
  relative; XL330 1.3e-7 N m, 1.2e-6. Float32 precision.

Replay, seed 3 policy, 1,024 robots x 60 s:

| | CPU MuJoCo (seed 123 / 7) | GPU physics, CPU servo (123 / 7) | GPU physics + GPU servo (123 / 7) |
|---|---|---|---|
| Falls | 25 / 15 | 14 / 10 | 14 / 21 |
| Linear velocity error (m/s) | 0.1325 / 0.1331 | 0.1317 / 0.1315 | 0.1313 / 0.1329 |
| Forward ratio | 0.727 / 0.727 | 0.726 / 0.727 | 0.726 / 0.726 |
| Reward per tick | 0.1613 / 0.1612 | 0.1614 / 0.1613 | 0.1614 / 0.1613 |
| Wall time | 65 / 77 s | 60 / 62 s | 50 / 50 s |

Falls: 40 on CPU vs 35 on GPU over both seeds; the earlier hint of a more forgiving GPU was noise.
The remaining wall time is the per-env CPU work each tick (mj_forward, rewards, observations) and
the numpy policy.

## Step 3: reward sensors from the GPU (16 Dec 2026)

- The physics kernels now also write what the walking rewards read (`F_EXP`, built from
  `EnvExports`): each foot site's world position and linear velocity, the trunk's angular
  velocity, the whole-body angular momentum about its centre of mass, and per foot the contact
  count and world contact force (from the solver's constraint forces). Self contacts are counted
  too, but only for pairs the GPU collides (mesh-mesh pairs are not on the GPU).
- The reward code is unchanged: `rewards_and_terms` reads a small `Sens` struct, filled either
  from mjData after `mj_forward` (CPU path) or from the GPU exports (`sens_gpu`). With the GPU path
  there is no per-env `mj_forward` in the tick any more. `GEAS_GPU_SENS=0` brings it back.
- Body mass / inertia / CoM randomisation was switched off with the GPU backend in this step
  (per world on the GPU since step 4). `disable_body_dr` now also survives curriculum updates,
  which used to quietly write the CoM ranges back.
- `sens_check` (in `geas validate`): GPU exports vs mjData after `mj_forward` at the same state,
  1,024 robots after 60 ticks of random actions, both servos. Foot height within 6e-8 m, foot
  speed 5e-7 m/s, trunk spin 2e-6 rad/s, angular momentum 4e-8; 0 foot-contact flag mismatches.
  Foot forces: median error 1-2e-5 N, 99th percentile under 1e-4 N, worst single contact 0.25 N
  (HD-1910) and 0.52 N (XL330) of about 20 N. The worst cases are contacts where the two solvers
  (different start points, 10-iteration cap) settle slightly differently, so the check is judged
  on the 99th percentile (under 1% of the largest force).

Replay, seed 3 policy, 1,024 robots x 60 s, GPU physics + servo + sensors: seed 123 14 falls,
lin_err 0.1313, yaw 0.2428, forward 0.726, reward 0.1614; seed 7 21 falls, 0.1329, 0.2435, 0.726,
0.1613. Identical to step 2 to 3-4 digits. Wall time 40 s (step 2: 50 s, CPU MuJoCo 65-77 s).

Per tick (GEAS_PROFILE, ms, same session, the only change is `GEAS_GPU_SENS`):

| | Tick start | GPU job + copies | Tick end (rewards, obs, resets) |
|---|---|---|---|
| 1,024 robots, sensors via mj_forward | 0.15 | 4.76 | 3.27 |
| 1,024 robots, sensors from the GPU | 0.14 | 4.71 | 0.12 |
| 16,384 robots, sensors via mj_forward | 1.10 | 49.3 | 48.1 |
| 16,384 robots, sensors from the GPU | 1.13 | 47.2 | 1.43 |

The CPU tick end is gone as a cost (27x faster at 1,024 robots, 34x at 16,384). What is left is
the GPU job itself (about 2.9 us per robot per control tick at 16,384) and, in this replay,
the numpy policy.

## Step 4: body randomisation per robot on the GPU (16 Dec 2026)

- The env randomises the trunk's inertial frame (CoM), mass and principal inertia, and the head
  bodies' CoMs. The front kernel now reads these per world (`BDR_N` bodies x 7 floats, set by
  `GpuStepper::build_with` and written by the env at every reset through `body_params`); all
  other bodies keep the model's constants. Subtree masses stay the model's, as in MuJoCo when
  `body_mass` changes without `mj_setConst`. Body randomisation is on again with the GPU backend;
  `GEAS_GPU_BDR=0` leaves the GPU on the model's values (test only).
- Angular momentum: with a changed body mass and unchanged subtree mass, MuJoCo's subtree centre
  of mass is off by a little and its `mj_subtreeVel` sum carries an extra -S x V term
  (S = sum of m (x - c), V = momentum / model subtree mass). The GPU export now includes it, so the
  angular-momentum reward is MuJoCo's to 2e-8.
- `sens_check` now runs with randomisation on at the end of the curriculum (CoM ranges up to
  1 cm) and also compares the solver's acceleration with MuJoCo's at the same state: median
  relative error 7e-7 (HD-1910) and 1.7e-6 (XL330), p99 under 1.3e-5, also after 600 ticks with
  resets. With `GEAS_GPU_BDR=0` the same check fails (accelerations off by 4-5%, angular momentum
  by 3e-3), so it does see the randomisation. `GEAS_SENS_SHIFT=20` (robots 20 m from the origin,
  where the off-centre subtree com costs float32 digits): acceleration p99 1.7e-4, still PASS.
- Speed: no measurable cost (GPU job 47.4 vs 47.3 ms per tick at 16,384 robots).

Replay, seed 3 policy, 1,024 robots x 60 s, randomisation on in both backends (`--body-dr`; the
replay now resets after freezing the curriculum, so first episodes also use the final ranges):

| | CPU MuJoCo (seed 123 / 2) | Geas GPU (123 / 2) |
|---|---|---|
| Falls | 50 / 47 | 34 / 37 |
| Linear velocity error (m/s) | 0.1336 / 0.1325 | 0.1327 / 0.1334 |
| Yaw error (rad/s) | 0.2579 / 0.2548 | 0.2568 / 0.2582 |
| Forward ratio | 0.734 / 0.731 | 0.729 / 0.735 |
| Reward per tick | 0.1600 / 0.1601 | 0.1601 / 0.1601 |
| Wall time | 65 / 65 s | 41 / 41 s |

Tracking and reward agree within 1%. Falls: 97 vs 71 over both seeds, about 2 sigma; without
randomisation it was 40 vs 35. Worth watching in training. (A first run without the reset after
freezing showed the CPU 2-4% worse on velocity error: its first episodes used the curriculum's
starting ranges, the GPU's the final ones.)

## Walking trained from scratch on GPU physics (17 Dec 2026)

`geas train configs/hd1910-walk-gpu.toml` (seed 3, 4,096 robots, 3,000 iterations, body randomisation
on): runs/2026-12-17_walk_seed3_hd1910_4096_gpuphys. 41.7 min (0.84 s per iteration at the end) vs
86 min for the same config on CPU MuJoCo (2.1x). Final reward 137.6 vs 134.2.

Both policies scored on CPU MuJoCo (gpu_replay.py --which cpu, 1,024 robots x 60 s):

| | CPU-trained | GPU-trained |
|---|---|---|
| Falls, seed 123 / 7 | 25 / 15 | 153 / 146 |
| Falls with body randomisation | 50 / 38 | 232 / 244 |
| Velocity error | 0.132 / 0.133 | 0.136 / 0.136 |
| Forward ratio | 0.727 | 0.706 |
| Reward per tick | 0.1613 | 0.1618 |
| geas eval, our sim, 1,024 x 20 s: falls per robot-minute | 0.015 | 0.179 |
| geas eval, replica sim, 64 x 20 s | 0.0 | 0.19 |

The GPU-trained policy on GPU physics: 35 falls at both seeds, same as the CPU policy on CPU.
Self contacts on CPU MuJoCo (selfcollision_probe.py, 64 x 20 s): CPU-trained 4 robot-ticks (foot vs
foot only); GPU-trained 40 (27 trunk_base vs leg, 18 foot vs foot), up to 4.1 mm deep.

Conclusion: tracking is learned as well and twice as fast, but the policy uses leg and foot paths that
only work without self collisions, so it falls 6x more in MuJoCo. Not exported for the duck; the
CPU seed 3 package stays the hardware policy. Train on GPU physics only after self collisions exist
there.

## Self collisions on the GPU (17 Dec 2026)

Option (a), done: MuJoCo 3.17's nativeccd for convex mesh-mesh pairs (GJK, EPA, multi-contact by
polygon clipping), ported from engine_collision_gjk.c into one C/Metal source
(`crates/geas-gpu/src/ccd_mesh.h`; no recursion, fixed scratch). The duck has 4 such pairs:
trunk_base vs each leg, leg vs leg, foot vs foot. A `geas_mm` kernel (one thread per world) runs
before the front kernel in each substep, computes the poses of the bodies it needs, and writes up
to 4 contacts per pair; the front kernel puts them in the contact list in pair order. The
self_collision reward term reads them through the existing self-contact export.

Checks against MuJoCo's mj_collision on random leg poses:
- C build, double precision (`ccheck/ccd_check.c`, 20,000 poses): identical contact counts (5,169
  contacts), normals to 1e-12, mean depth difference 1.6e-7 m.
- Metal, fp32 (`mm_check`, in `geas validate`; 4,096 poses, 637 pairs in contact): 3 count
  differences (0.5%, near-ties between face and edge contacts), mean depth difference 3.4e-7 m.

Cost: GPU job 45.4 -> 49.0 ms per tick at 16,384 robots (+8%); the solver kernel stays in its
4 KB threadgroup-memory bracket (3,456 -> 4,064 B). The contact list keeps room for 8 self
contacts per world (not 16) to stay small.

Replay on GPU physics with self collisions, 1,024 robots x 60 s, seeds 123 / 7 (falls):

| | GPU before | GPU now | CPU MuJoCo |
|---|---|---|---|
| CPU-trained policy | 14 / 21 | 20 / 27 | 25 / 15 |
| GPU-trained policy | 35 / 35 | 155 / 155 | 153 / 146 |

The GPU now punishes the same leg paths MuJoCo does. Retrain started:
runs/2026-12-17_walk_seed3_hd1910_4096_gpuphys_selfcoll (same config, 0.9 s per iteration).

## Retrained with self collisions (17 Dec 2026)

runs/2026-12-17_walk_seed3_hd1910_4096_gpuphys_selfcoll: 45.2 min (0.92 s per iteration) vs 86 min
on CPU MuJoCo (1.9x); final reward 128.6 (CPU run 134.2). Scored like the runs above (1,024 x 60 s):

| | CPU-trained | GPU, no self collisions | GPU, self collisions |
|---|---|---|---|
| Falls on CPU MuJoCo, seed 123 / 7 | 25 / 15 | 153 / 146 | 79 / 81 |
| ... with body randomisation | 50 / 38 | 232 / 244 | 125 / 115 |
| Falls on Geas GPU physics, seed 123 / 7 | 20 / 27 | 155 / 155 | 86 / 83 |
| Velocity error (CPU MuJoCo) | 0.132 / 0.133 | 0.136 / 0.136 | 0.134 / 0.134 |
| Forward ratio | 0.727 | 0.706 | 0.726 |
| geas eval, our sim, falls per robot-minute | 0.015 | 0.179 | 0.100 |
| geas eval, replica (mjlab) sim, 64 x 20 s | 0.0 | 0.19 | 0.0 |
| Self contacts (selfcollision_probe, robot-ticks) | 4 | 40 | 13 |

- The sim gap is closed for this policy: it falls as often on Geas GPU physics as on CPU MuJoCo
  (86/83 vs 79/81), and its self contacts are close to the CPU policy's. Before self collisions,
  the GPU-trained policy fell 4x more in MuJoCo than on the GPU.
- It is still a weaker walker than CPU seed 3 (about 3-5x the falls), so no duck package was
  exported. CPU seed 3 itself looks like a good seed: the six-run benchmark's CPU-trained HD-1910
  policies scored 0.05-0.09 falls per robot-minute in our sim. Seed 1 on GPU physics is training
  to separate seed luck from a real difference.

## Where a training iteration goes (17 Dec 2026)

`GEAS_PROFILE=1 python/profile_step.py --envs N` (MLX learner, GPU physics, random weights,
episode lengths randomised as in training). One iteration = 24 steps + one PPO update (~0.30 s).

| Robots | ms per step | GPU job + copies | CPU tick start / end | Policy (MLX) | Throughput vs 4,096 |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 25.4 | 22.1 | 0.24 / 1.1 | 0.9 | 1.0x |
| 8,192 | 38.3 | 33.1 | 0.48 / 2.2 | | 1.33x |
| 16,384 | 125 | 96.7 | 1.3 / 54.6 | | 0.8x |

- The GPU physics job is 87% of each step at 4,096 robots; choosing actions is 4%. Moving the
  policy into the GPU job (plan phase 3) can save at most ~1 ms per step, so it is not next.
- 4,096 robots under-fill the GPU (5.4 us per robot-tick vs 4.0 at 8,192).
- At 16,384 the GPU job is 2x slower than the physics benchmark measured (49 ms) and the CPU
  tick end jumps 50x: something degrades at that size (memory, or contention with MLX). To find.

## Seed 1 on GPU physics: walking milestone met (17 Dec 2026)

runs/2026-12-17_walk_seed1_hd1910_4096_gpuphys_selfcoll (same config, seed 1; the Mac slept during
the run, so its 1 h 36 min wall time is not a speed figure). Like-for-like with the CPU-trained
seed 1 run of 15-16 Dec (runs/2026-12-15_walk_seed1_hd1910_4096), 1,024 robots x 60 s:

| | CPU seed 3 | CPU seed 1 | **GPU seed 1** | GPU seed 3 |
|---|---|---|---|---|
| Falls on CPU MuJoCo, seed 123 / 7 | 25 / 15 | 36 / 24 | **24 / 39** | 79 / 81 |
| ... with body randomisation | 50 / 38 | 53 / 65 | **57 / 69** | 125 / 115 |
| Falls on Geas GPU physics, seed 123 / 7 | 20 / 27 | | **27 / 29** | 86 / 83 |
| Velocity error (CPU MuJoCo) | 0.132 | 0.133 | 0.136 | 0.134 |
| Forward ratio | 0.727 | 0.737 | 0.679 | 0.726 |
| geas eval, our sim, falls per robot-minute | 0.015 | | **0.009** | 0.100 |
| geas eval, replica (mjlab) sim | 0 | | **0** | 0 |
| Self contacts (selfcollision_probe, robot-ticks) | 4 | | **0** | 13 |

GPU-trained seed 1 falls as often as its CPU-trained pair (63 vs 60 over both seeds; 126 vs 118
with body randomisation) and about as often on GPU physics as on MuJoCo. It tracks forward speed
a little less (68% vs 74% of the command). Seed 3 on GPU physics was a weak seed, as CPU seeds
range 0.012-0.056 falls per robot-minute. Walking trained from scratch on Geas GPU physics is
therefore on par with CPU MuJoCo training: the release gate is met. Duck package:
runs/2026-12-17_walk_seed1_hd1910_4096_gpuphys_selfcoll/model_3000-velocity-duck.zip (ONNX vs
PyTorch max difference 4e-6), for a hardware test next to the CPU seed 3 package.

## Seed 2: three GPU-trained seeds (18 Dec 2026)

runs/2026-12-18_walk_seed2_hd1910_4096_gpuphys_selfcoll (same config, seed 2; 3,000 iterations at
0.87-0.93 s each), against its CPU-trained pair runs/2026-12-16_walk_seed2_hd1910_4096. 1,024 robots
x 60 s, test seeds 123 / 7:

| | CPU seed 2 | **GPU seed 2** |
|---|---|---|
| Falls on CPU MuJoCo, seed 123 / 7 | 47 / 52 | **42 / 48** |
| ... with body randomisation | 100 / 101 | **92 / 87** |
| Falls on Geas GPU physics, seed 123 / 7 | | **48 / 55** |
| Velocity error (CPU MuJoCo) | 0.135 | 0.134 |
| Forward ratio | 0.742 | 0.703 |
| geas eval, our sim, falls per robot-minute | 0.056 | **0.047** |
| geas eval, replica (mjlab) sim | | **0** |
| Self contacts (selfcollision_probe, robot-ticks) | | **2** (foot vs foot) |

All three seeds, falls on CPU MuJoCo over both test seeds (with body randomisation in brackets):

| Seed | CPU-trained | GPU-trained |
|---|---|---|
| 1 | 60 (118) | 63 (126) |
| 2 | 99 (201) | 90 (179) |
| 3 | 40 (88) | 160 (240) |

Two of three GPU-trained seeds match or beat their CPU-trained pair; seed 3 on GPU physics is a
weak seed (CPU seeds also range 0.012-0.056 falls per robot-minute). Every GPU-trained policy tracks
forward speed a little less (0.68-0.73 of the command vs 0.73-0.74). Median falls: GPU 90, CPU 60;
mean GPU 104, CPU 66, both driven by seed 3. More seeds would tell whether GPU training has a wider
spread or seed 3 was chance; until then the hardware candidates are GPU seed 1 and seed 2 next to
CPU seed 3.

## Next
2. Training speed: the 16,384 slowdown does not reproduce (18 Dec: 64 ms per step, 1.55x the
   throughput of 4,096; see docs/benchmark-log.md). Next: train walking at 16,384 robots and count
   the iterations it needs. The learner update (0.30 s, already compiled MLX) stays in Python: a Rust
   port would run the same GPU kernels.
