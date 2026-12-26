# Checking that Geas GPU physics agrees with MuJoCo: neighbour and paired transfer checks

Two checks added on 26 Dec 2026, after reading how
[metamorphysics/mmp_sgs_uwlab](https://github.com/metamorphysics/mmp_sgs_uwlab) checked its CUDA
port of a UW Lab task against the original (its `docs/port_report.md`).

## Neighbour check (`neighbour_check`, part of `geas validate`)

A world's result must have the same bits whatever the other worlds hold. mmp_sgs_uwlab hit an
nvcc/ptxas bug (12.8 to 13.4) in which worlds read each other's memory; the same class of compiler
or kernel bug on Metal would show up here.

It builds the training configuration (walking task, both servos, GPU servo kernel, self collisions,
front and solver kernels, body randomisation at the end of the curriculum), runs 40 ticks of random
actions so the worlds differ, snapshots every per-world GPU buffer and steps 3 control ticks on the
GPU from it five ways: as is, as is again, worlds reversed, shuffled, and every odd world given
another world's state. Each world must end with the same bits as the first run from the same start:
qpos, qvel, controls, dof parameters, pair friction, warm start, loads and exports, servo state, body
parameters, constraint rows, Newton iterations and mesh-mesh contacts. A control moves one world's
velocity by one unit in the last place and requires that exactly that world, and no other, changes.

`geas validate` runs it with 1,000 worlds, not a multiple of 32, so the last SIMD group of the
one-thread-per-world kernels (servo, mesh-mesh) is part-empty. `neighbour_check --envs 16384` also
passes on the M2 Max.

The first version failed at 16,384 worlds for the HD-1910 (5 to 8 worlds per case). Every differing
float was a stored mesh-mesh contact beyond its slot's contact count: `geas_mm` writes the count and
that many contacts and leaves the rest of the slot from earlier substeps, and the front kernel reads
only the counted contacts. Everything else matched bit for bit. The check now compares what the
physics reads.

## Paired transfer check (`geas transfer`, `python/transfer_check.py`)

```bash
geas transfer runs/<run>/model_3000.npz --envs 1024 [--motor hd1910] [--json out.json]
```

One walking policy plays the same episodes on CPU MuJoCo and on Geas GPU physics: the same start
states, commands, pushes and observation noise. Only the physics differs. Each env runs its first
episode (20 s at most). Three envs run in lockstep:

- **cpu**: CPU MuJoCo, the reference;
- **cpu_nudged**: CPU MuJoCo with every env's first velocity moved by 1e-6 m/s, the control;
- **gpu**: Geas GPU physics, the test.

**Pairing.** Before this, CPU vs GPU replays (`gpu_replay.py`) were not paired even with the same
seed: the CPU servo draws its random command delay (3 to 6 substeps) from the env's random stream,
which also draws commands, pushes and noise, while the GPU servo has its own. After the first tick
the two engines saw different commands. Now `ae_set_fixed_act_delay` fixes the delay for the check
(a fixed delay draws nothing; training, which uses a range, is unchanged) and `ae_reseed` re-seeds
every env alike. Two CPU runs with the same seed stay bit-identical; the script counts env-ticks in
which a pair's commands differed while its runs were still together, and fails if there are any.

**Verdict.** Walking is chaotic: even the control's runs come apart within seconds, and some
episodes end differently. So the share of episodes with the same outcome says little. What tells a
physics difference apart is the split of falls that happen in one engine only: about even when the
physics agrees, lopsided when one engine makes falls more likely. The check runs McNemar's exact
test on that split and fails below p = 0.01 (`--alpha`). Episodes that fall in one engine only are
listed by env index, with when the two runs came apart and on what (base velocity, angular velocity,
gravity direction, joint positions).

### Results, 26 Dec 2026 (M2 Max, HD-1910, 1,024 episodes, seed 123, delay 4 substeps)

| Policy | Falls cpu / nudged / gpu | One engine only, control | One engine only, test (cpu / gpu) | p | Together at 5 s, control / test |
|---|---|---|---|---|---|
| CPU-trained seed 3 (2026-12-16_walk_seed3_hd1910_4096) | 8 / 7 / 7 | 2 / 1 | 6 / 5 | 1.0 | 44 % / 39 % |
| GPU-trained seed 1 (2026-12-17_walk_seed1_..._gpuphys_selfcoll) | 9 / 6 / 9 | 5 / 2 | 5 / 5 | 1.0 | 42 % / 37 % |
| GPU-trained seed 3, trained without self collisions (2026-12-17_walk_seed3_..._gpuphys) | 33 / 35 / 36 | 13 / 15 | 11 / 14 | 0.69 | 44 % / 40 % |
| The same policy, GPU self collisions off (`GEAS_GPU_SELFCOLL=0`) | 33 / 35 / 10 | 13 / 15 | **26 / 3** | **1.5e-5** | 44 % / 40 % |

The last row is the known-bad case of 17 Dec (a policy that only walks without self collisions),
replayed on physics without self collisions: the check fails it clearly. The share of episodes with
the same outcome was 97.2 % there and 97.3 % in its control, which is why that number is not the
verdict. Runs come apart a little faster against the GPU than against the 1e-6 nudge (37 to 40 %
still together after 5 s, against 42 to 44 %), as float32 against float64 and a different solver
start would make them; not enough to change which episodes fall.

About 65 s for 1,024 episodes. Single-step agreement stays with `sens_check` and `full_check`.
