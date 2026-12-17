# Six-run walking benchmark (B3 / B7), final, 14 Dec 2026

Task: `Velocity-Flat-MicroDuck` (XL330) and `-HD1910`, replica @ 034bb0c, 4096 envs, 3000 PPO
iterations (24 steps per env), seed 42, rsl_rl 5.0.1 with the replica's hyperparameters. All runs
used the same armature-sim code (before the 13 Dec self-collision fix).

## Speed

| Run | Pipeline | Hardware | s / iteration | 3000 iterations | Episode > 900/1000 ticks first at | Final episode length | Cost |
|---|---|---|---:|---:|---|---:|---:|
| G-HD | standard mjlab, MuJoCo Warp, CUDA | RTX PRO 6000 (JarvisLabs) | 0.98 | 49.4 min | iter 191, 3.2 min | 982 | ~Rs 171 |
| G-XL | standard mjlab, MuJoCo Warp, CUDA | RTX PRO 6000 | 0.98 | 49.0 min | iter 127, 2.1 min | 947 | ~Rs 169 |
| R-HD | our Rust env (28 vCPU) + CUDA learner | same JarvisLabs box | **0.80** | **39.3 min** | iter 273, 3.6 min | 993 | ~Rs 136 |
| R-XL | our Rust env + CUDA learner | same box | **0.79** | **39.0 min** | iter 100, 1.3 min | 940 | ~Rs 135 |
| M-HD | our Rust env + MPS learner | M2 Max laptop | 2.01 | 101.0 min | iter 247, 8.0 min | 964 | free |
| M-XL | our Rust env + MPS learner | M2 Max laptop | 2.13 | 107.0 min | iter 129, 4.7 min | 956 | free |
| MLX-HD (14 Dec) | our Rust env + **MLX learner** (python/mlx_ppo.py) | M2 Max laptop | **1.81** | **90.9 min** | iter 294, 8.5 min | 975 | free |

## Final policy quality (model_2999)

Falls per robot-minute / yaw-rate error (rad/s) / forward speed achieved vs commanded.
Rust sim: 64 envs x 1000 ticks. Replica's own mjlab sim: 64 envs x 500 ticks (CPU), so one fall = 0.09.

| Run | In our Rust sim | In the replica's mjlab sim |
|---|---|---|
| G-HD | 0.05 / 0.48 / 71% | 0 / 0.27 / 69% |
| R-HD | 0.05 / 0.29 / 81% | 0 / 0.36 / 70% |
| M-HD | 0.09 / 0.30 / 73% | 0 / 0.35 / 64% |
| G-XL | 0.38 / 0.41 / 58% | 0.09 / 0.27 / 52% |
| R-XL | 0.19 / 0.25 / 56% | 0.28 / 0.33 / 47% |
| M-XL | 0.23 / 0.25 / 58% | 0.47 / 0.33 / 51% |
| MLX-HD (model_3000) | 0.09 / 0.28 / 72% | 0 / 0.33 / 66% |

## What it says

- Policies trained in our Rust env are about as good as the standard pipeline's, judged in the
  replica's own simulator (which our runs never trained in): HD-1910 0 falls and 64 to 70% forward
  speed for all three; the standard run turns a little better (0.27 vs 0.35 rad/s).
- On the same JarvisLabs box, our Rust env (CPU physics) + GPU learner trains ~20% faster than the
  standard GPU pipeline (0.80 vs 0.98 s per iteration, 39 vs 49 min).
- The M2 Max laptop takes ~2x the GPU time per iteration (about 1 h 45 min per full run), free.
  Robots survive almost the whole episode after 5 to 8 min on the laptop.
- XL330 walks worse than HD-1910 in every pipeline (47 to 58% forward speed), so that is the task
  and robot, not our port.

## MLX learner on the Mac (added 14 Dec)

MLX-HD is the same task, seed and hyperparameters with the learner ported to MLX (Apple GPU via
Metal) instead of rsl_rl on PyTorch MPS. Same policy quality as M-HD in both sims (replica sim:
0 falls, 0.33 vs 0.35 rad/s yaw error, 66% vs 64% forward speed); reward curve the same shape
(final 131 vs 128). About 10% faster over the run (1.81 vs 2.02 s/iter, 90.9 vs 101 min); the
learning step is ~2x faster (0.34 s vs ~0.7 s) but CPU physics is now ~80% of each iteration.
Both runs slow down by ~10% over 90+ minutes (likely thermals). Caveat: MLX-HD used the current env
(with the 13 Dec self-collision fix), M-HD the older one. 0 skipped updates after the ELU fix
(see docs/mlx-learner.md for the MLX ELU gradient bug that crashed the first attempt).

## Cost and incidents

- JarvisLabs balance: ~Rs 1,218 before, Rs 378.68 after (~Rs 839 total).
- Instance 609527 was paused at ~15:50Z on 13 Dec, partway through the first R-HD, cause unknown
  (not our watcher). Resumed 22:11Z; JarvisLabs gave the resumed instance a new ID, so the
  watcher's destroy of the old ID failed and the instance idled ~35 min after finishing (~Rs 120)
  until destroyed manually at 00:08Z on 14 Dec. Fix for next time: look up the ID by name after resume.
- The box's own replica-sim evals failed (policy on CPU, env on CUDA); redone on the Mac CPU.
