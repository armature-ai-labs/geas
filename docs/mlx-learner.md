# MLX learner (Apple GPU through Metal)

`python/mlx_ppo.py` is a port of rsl_rl 5.0.1's PPO to Apple's MLX, on the same Rust env
(`python/armature_np.py`, no PyTorch). It exists to use the Apple Silicon GPU better than PyTorch MPS.

## Setup (once, on the Mac)

    cd armature-sim
    uv venv .venv-mlx --python 3.12
    uv pip install --python .venv-mlx/bin/python mlx numpy

Kept separate from the replica's uv-locked PyTorch env on purpose.

## Train

    .venv-mlx/bin/python python/mlx_ppo.py --task velocity --motor hd1910 --envs 4096 --iters 3000 --torch-checkpoints

* Writes `model_N.npz` (weights, both observation normalisers, Adam state, lr, iteration).
* `--torch-checkpoints` also writes `model_N.pt` in rsl_rl's layout next to each one (through
  `python/mlx_to_torch.py` in the PyTorch env), so `eval_policy.py`, `eval_standup.py`,
  `studio_eval.py`, `export_onnx.py` and the Training Studio work unchanged.
* `--resume model_N.npz` (or the `.pt` next to it) continues a run.
* Logs use rsl_rl's line names, which the Studio parses.

In the Training Studio the MLX runs are separate recipes: `armature-<motor>-<task>-mlx`
(experiment folders `armature_<motor>_<task>_mlx`), shown on macOS.

## What matches rsl_rl

Same network (512-256-128 ELU, separate actor and critic), empirical obs normalisers (eps 1e-2,
updated every env step), scalar Gaussian std (init 1.0), 24 steps per env, GAE 0.99 / 0.95 with
time-out bootstrapping, whole-batch advantage normalisation, 5 epochs x 4 minibatches from one
permutation, clipped surrogate and value loss (0.2), value coef 1.0, entropy coef 0.01, grad-norm
clip 1.0 per network, Adam 1e-3 with the KL-adaptive schedule (applied before each step), random
initial episode lengths. The minibatch update is one compiled MLX graph (`mx.compile`); compiled
and uncompiled give identical losses.

Checks: KL and lr traces behave like rsl_rl (both drop lr to 1e-5 in the first iteration at small
env counts and climb back); converted checkpoints reproduce the MLX actor to 1.7e-6 and export to
ONNX (max diff 1e-6); Studio smoke, pause/resume/stop and export pass with the MLX recipe.

## First speed numbers (M2 Max, 14 Dec, contended)

Measured while an XL330 Studio run was training on the same Mac, so absolute times are high; the
two learners ran back to back under the same load. HD-1910 walking, 4096 envs, iterations 2-8:

| learner | learning step | whole iteration | steps/s |
|---|---|---|---|
| PyTorch MPS (rsl_rl) | 0.70-1.02 s | ~3.2 s | ~30k |
| MLX | 0.38-0.58 s | ~2.7 s | ~37k |

MLX roughly halves the GPU learning time; the iteration is now about 80% physics on the CPU. The
uncontended 3000-iteration benchmark against M-HD (PyTorch MPS, 2.01 s/it, 101 min) is queued
for when the XL330 run finishes.

Note: MLX's Linux CPU build has no fast BLAS (a 1536x512x256 matmul is 17x slower than numpy), so
cloud CPU timings of this learner mean nothing; use it on a Mac.

## Next levers

1. Overlap physics and inference: split the envs in two halves and step one on the CPU while the
   GPU runs the policy for the other (inference is small, so the gain is modest).
2. GPU physics on Apple Silicon is the big one; no production-ready MuJoCo-on-Metal exists yet
   (MuJoCo-MLX-Cpp lacks the sensors we use). Worth re-evaluating, or porting the hot parts of
   our env.

## Bug found in the first full run (14 Dec): mlx.nn.elu gradient

The first uncontended 3000-iteration run died at iteration 141: critic value loss went NaN, then the
policy output NaN actions and the Rust env panicked on NaN controls (`runs/mlx_bench_hd1910_velocity_crash1`).
Diagnostics (now printed every iteration: grad norms, max |reward|/|return|/|advantage|, non-finite
env values) showed clean data (returns below 9) but NaN critic gradients from about iteration 145.

Cause: `mlx.nn.elu(x)` is `where(x > 0, x, exp(x) - 1)`. For x above ~88 the unused `exp(x)` overflows
and its gradient (inf * 0) is NaN, even though the forward value is fine. PyTorch's fused ELU has no
such problem. Fix: `where(x > 0, x, exp(min(x, 0)) - 1)` in `mlx_ppo.py` (identical values, finite
gradient). Also added: a guard that skips a minibatch update (parameters and Adam state untouched)
if its loss or gradient norm is non-finite, reported as a WARNING line; non-finite env values are
zeroed and reported. The rerun with the fix had 0 warnings past iteration 210, where the guarded run
without it had already skipped 35 updates. Worth reporting upstream to ml-explore/mlx.

## Full benchmark result (14 Dec, uncontended, HD-1910 walking, 3000 iterations)

1.81 s/iter (collection 1.47 s, learning 0.34 s), 90.9 min, vs PyTorch MPS 2.02 s/iter, 101 min.
Quality equal to the PyTorch run in both sims (`docs/six-run-benchmark.md`, row MLX-HD). 0 warnings.
Decision: MLX is the default learner on the Mac (Studio `-mlx` recipes); PyTorch stays for eval,
export and as a fallback. The next speed lever is physics, not the learner.
