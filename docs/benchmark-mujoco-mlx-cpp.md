# MuJoCo-MLX-Cpp on the M2 Max (15 Dec 2026, first pass)

[genesisinteractive/MuJoCo-MLX-Cpp](https://github.com/genesisinteractive/MuJoCo-MLX-Cpp) at 9f4849f
(21 Feb 2026), built in `~/Downloads/Armature Lab/bench/MuJoCo-MLX-Cpp`.

## Build

- Current MuJoCo (3.17, 4.1) and MLX (0.32.5) do not compile with it. Built against the versions of
  its last commit: MuJoCo 3.5.0, MLX 0.30.6 (`uv pip install mlx==0.30.6 mlx-metal==0.30.6 mujoco==3.5.0`).
- One build fix for Xcode 21 clang: `mx::array x{mx::array(...)}` member initialisers in
  `src/internal.h`, `src/batched.cpp`, `src/constraint_vmap.cpp` became `mx::array x = ...;`
  (brace init now picks the initializer-list constructor). No change to what the code computes.
- The pip MuJoCo dylib's `@rpath/mujoco.framework/...` install name needs a symlinked framework dir.
- Upstream CMake builds 6 of the 33 test programs; a `geas_all_tests` target was added to build all.

## Conformance (L0 for this comparator)

The README claims 237 tests in 28 suites, all passing. At HEAD:

| Test program | Result |
|---|---|
| test_math_full | 17/17 pass |
| test_linalg_full | 11/11 pass |
| test_batched_diag (humanoid) | 7/7 pass |
| test_batched, test_io (humanoid) | pass |
| test_metal_synth (humanoid, not its synth model) | 8/10 |
| 26 other suites (collision, friction, tendons, equality, solver, RK4, implicit, ...) | abort: "Single-env MLX pipeline removed. Use the batched API" |

So the published per-feature conformance suites cannot run on the current code: they call the
single-environment pipeline that was removed. Only the batched path is testable today.

## Throughput, Gymnasium humanoid

| Engine | Setting | Physics steps/s |
|---|---|---:|
| MuJoCo-MLX-Cpp `bench_baseline`, batched GPU | 64 envs | 94 |
| MuJoCo-MLX-Cpp `bench_baseline`, scalar | 1 env | 1,362 |
| geas-bench (MuJoCo C 3.17 + rayon, 12 threads) | 64 / 1024 / 4096 envs | 130,860 / 150,496 / 173,372 |

geas-bench uses 10 solver iterations and 20 line-search iterations, stand pose plus noise.
The repo's headline 73K steps/s (8192 envs, Metal + vmap) comes from the separate Python package
MuJoCo-MLX (`examples/train_humanoid.py`), not from this C++ baseline; not reproduced yet.

Next: run the MuJoCo-MLX Python vmap path at 4096 and 8192 envs with matched solver settings,
and check whether it loads the microDuck model (the batched path is Euler-only and has no sensors).
