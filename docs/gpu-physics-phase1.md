# Geas GPU physics, phase 1

Goal of phase 1: the full microDuck physics step on the Apple GPU, matching MuJoCo C. Three parts:

- 1a: contact-free step (done 15 Dec 2026).
- 1b: collisions (foot meshes vs floor) and constraint rows (contacts, joint limits, dof friction)
  (done 15 Dec 2026). Mesh-vs-mesh self-collision is not done yet.
- 1c: the Newton solver (pyramidal cones) and the full step (done 15 Dec 2026). Correct; not fast yet.

## 1a: contact-free step (`geas_step`)

Per sub-step, inside one kernel launch (one SIMD group of 32 lanes per world, state in threadgroup
memory), in MuJoCo's order:

1. `mj_kinematics`, `mj_comPos`, `mj_crb`: poses, com inertias and motion axes, mass matrix.
2. `mj_comVel` fused with the forward pass of `mj_rne`: body velocities and accelerations.
3. Rest of `mj_rne`: body forces, backward sum, `qfrc_bias`.
4. `mj_passive` (dof damping, hinge springs) and `mj_fwdActuation` (joint actuators with fixed gain
   and no or affine bias: motors and position servos; control and force clamping).
5. Mass matrix L'DL factorisation along the dof tree and solve (MuJoCo's `mj_factorI` /
   `mj_solveLD`), parallel: each lane updates one ancestor row.
6. Euler (with or without eulerdamp) or implicitfast integration (`M + dt*D`, D = damping minus
   the actuator velocity gain), `mj_advance` and `mj_integratePos`.

Per-world inputs: qpos, qvel, ctrl, and dof damping and armature (the env randomises these).

Check: `target/release/step_check` (also run by `geas validate`). Two variants of the walking scene:
`raw` (as in the XML: Euler, position servos, dt 0.002) and `geas` (geas-core's edits: implicitfast,
torque motors with a force limit, dt 0.005, random damping and armature per world). MuJoCo C runs
with constraints disabled.

### Results, M2 Max, microDuck walking scene (15 Dec 2026)

L0 against MuJoCo C 3.17 (float64), 256 random states (pose, velocities of up to 3 rad/s, controls):

| Quantity | raw | geas |
|---|---|---|
| qfrc_bias, max error relative to the world's largest entry | 3.3e-7 | 3.8e-7 |
| qacc_smooth, max relative error | 1.8e-6 | 3.2e-7 |
| One step: qpos max error | 1.2e-7 | 1.1e-7 |
| 100 steps: qpos error median / max | 8.8e-7 / 2.0e-6 | 1.3e-6 / 7.0e-6 |

Both PASS. The MuJoCo Gymnasium-style humanoid (`mujoco_warp/test_data/humanoid/humanoid.xml`, Euler
with eulerdamp off, 21 motors) also passes: bias 8.2e-7, one-step qpos 6.2e-7.

Speed, contact-free physics steps per second (4 sub-steps per launch; CPU = MuJoCo C `mj_step` with
constraints disabled on all 12 cores):

| Worlds | GPU | CPU | GPU / CPU |
|---|---|---|---|
| 1,024 | 2.1M | 1.4M | 1.5x |
| 4,096 | 5.8M | 1.5M | 3.7x |
| 16,384 | 7.3M | 1.3M to 1.5M | 4.8x to 5.8x |

Humanoid (nv 27): 3.6M steps per second at 16,384 worlds (1.8x CPU).

### What set the speed

1. First working version: 1.2M steps/s (0.7x CPU). The mass-matrix factorisation ran on one lane.
2. Factorisation and solve spread over lanes (one ancestor row per lane, `simd_sum` for the last
   solve pass), and SIMD-group barriers instead of threadgroup barriers: 3.35M (2.8x).
3. Threadgroup memory diet: 7.1 KB to 3.8 KB per world: 7.3M (2.2x).

The key measurement: throughput is set by how many worlds fit in a GPU core's 32 KB of threadgroup
memory, almost exactly. Adding dummy threadgroup memory to the same kernel:

| Memory per world | Worlds per core | Steps/s at 16,384 worlds |
|---|---|---|
| 7.1 KB | 4 | 3.24M |
| 9.1 KB | 3 | 2.55M |
| 14.1 KB | 2 | 1.68M |
| 21.1 KB | 1 | 0.85M |

So the kernel is latency-bound (long chains of small dependent steps per world), and every kilobyte
per world matters. The diet: no stored rotation matrices (recomputed from quaternions), no stored
joint axes or anchors (the dof axes are built in the kinematics pass, with the com term added once
the subtree com is known), a tree-sparse mass matrix (MuJoCo's row layout: 145 floats instead of 400
for the microDuck), the dof axis derivatives used on the fly instead of stored, body forces computed
in place over body accelerations, and one scratch area shared by the composite inertias and the
body velocities / accelerations.

### What this means for 1b and 1c

The constraint solver needs the Jacobian (rows x nv) and the Newton Hessian (nv x nv, or the sparse
rows). For the microDuck walking scene that could be 40 to 60 rows: 3 to 5 KB more per world if
kept in threadgroup memory, which would halve throughput again. Options to test before building
the solver:

- Keep the Jacobian in device memory (it is read in streaming passes) and only the Hessian factor
  and small vectors in threadgroup memory.
- Split the step into two kernels in one command buffer: the smooth part (current kernel, high
  occupancy) and the constraint part (its own memory budget), the pattern lucidrains' MLX engine
  uses for its cooperative solve.
- Fewer lanes per world (16 or 8) does not change memory per world, so it helps only once memory
  is no longer the limit.

The bar stays the lucidrains MLX engine on this Mac: about 2.4M full humanoid steps per second with
contacts at 16,384 worlds.

## 1b: collisions and constraint rows (`st_cons`, `cons_check`)

Ported from the MuJoCo 3.17 source (`engine_collision_convex.c`, `engine_core_constraint.c`):

- Plane vs convex mesh (`mjc_PlaneConvex`): hill climbing on the mesh's convex hull graph from the
  3x3x3 extrema seed, the deepest vertex, the hull face most anti-aligned with the plane normal,
  pruned to the largest-area quadrilateral (`hull4f`), up to 4 contacts per pair. Mesh data (hull
  graph, faces, normals) goes to the GPU in one 1.3 MB buffer for the two feet.
- Contact parameters as `mj_contactParam` (priority, solmix, max friction), margin and gap.
- Rows in MuJoCo's order: dof friction loss, joint limits, contacts (pyramidal, 4 rows per contact
  with condim 3, 1 row with condim 1). Per row: Jacobian, pos, margin, R (with `mj_diagApprox`,
  `getimpedance`, the pyramidal R), D, aref, vel.
- Rows live in device memory, not threadgroup memory.

Result, 1,024 random states near the floor per variant (feet on or through the floor, joints past
their limits, random velocities, friction loss and foot friction per world): contact count, row
count and row types identical in every compared world; contact points 1e-7 m, Jacobian 1.3e-7,
R 3e-5, aref 6e-5 relative. PASS.

Not supported yet: mesh vs mesh. The walking scene has 4 such pairs (trunk vs both shins, shin vs
shin, foot vs foot). In these deliberately extreme random poses about 30% of states have such a
contact in MuJoCo; those worlds are skipped in the checks. Next: measure how often it happens in
real walking rollouts, then port MuJoCo's GJK/EPA convex-convex path if it matters.

## 1c: Newton solver (`newton`, `solve_check`) and full step (`geas_step_c`, `full_check`)

Port of `mj_solPrimal` with `flg_Newton`: warmstart choice (warmstart vs smooth acceleration by
total cost), constraint update (Huber friction loss, quadratic contact and limit rows), gradient,
the convergence certificate, Hessian M + J'DJ with dense Cholesky (refactored when a row enters or
leaves the quadratic zone, where MuJoCo applies rank-one updates), the exact piecewise-quadratic
line search with MuJoCo's bracketing rules, and the same termination tests. The full step then
integrates with (M + dt*D) \ (qfrc_smooth + qfrc_constraint) and keeps the solver's qacc as the next
warmstart, as `mj_advance` does.

Results, M2 Max, 1,024 random states per variant:

| Check | raw | geas |
|---|---|---|
| Solver, cold start: qacc error p99 (relative) | 1.3e-6 | 1.4e-6 |
| Solver, cold start: mean iterations GPU / MuJoCo | 2.31 / 2.31 | 2.55 / 2.55 |
| Full step: qpos error p99 | 9.1e-8 | 9.1e-8 |
| Full step: qvel error p99 (relative) | 1.8e-6 | 1.8e-6 |
| 500-step drop test, root position difference median | 2.1e-7 m | 1.8e-7 m |

All PASS. With a warm start MuJoCo often stops at 0 iterations through its certificate; in float32
the certificate (1e-8) is out of reach, so the GPU does one iteration there.

Speed of the full step, 16,384 worlds, 4 sub-steps per launch, from the state the drop test ends in:

| Variant | Rows per world | Solver iterations (GPU = MuJoCo) | GPU steps/s | CPU steps/s (12 cores) |
|---|---|---|---|---|
| raw | 21 | 1 | 0.74M | 0.45M to 0.50M |
| geas | 29 | 3 | 0.34M | 0.35M |

Where the time goes (geas variant, by switching stages off): the Newton solver is about 85% of the
step; collisions and rows about 6%; the smooth part about 5%. Same iteration count as MuJoCo, so
the cost is per iteration: the solver works on device memory in long chains of small dependent
steps (Hessian build, Cholesky, triangular solves, line-search reductions) with only about 8 worlds
per GPU core. This is the phase 2 work, in order:

1. Exploit sparsity: friction-loss rows touch one dof (diagonal only); a foot contact touches 11 of
   20 dofs. Build the Hessian from the tree structure instead of dense loops.
2. Keep the hot solver vectors (search, gradient, row residuals) in threadgroup memory and the
   Hessian factor in registers across lanes, trading a little occupancy for far fewer device-memory
   round trips; measure both sides of the trade.
3. Fewer dependent steps per iteration: fuse the line-search evaluations, solve with the
   factor rows held per lane.
4. Then the lanes-per-world setting (32, 16, 8) and more worlds per core.

## Phase 2 start (15 Dec 2026, evening)

Self collision in real walking is rare. `python/selfcollision_probe.py` runs the HD-1910 walking
policy (runs/mlx_bench_hd1910_velocity/model_3000) in our env, 64 robots for 20 s, and lists every
contact each control tick: 5 of 64,000 robot-ticks (0.01%) had a self contact, all foot vs foot,
at most 1 mm deep; 1.9 foot-floor contacts per robot-tick. Mesh-vs-mesh stays after the speed work
for walking (stand-up uses a scene with more colliding parts and needs its own measurement).

Solver speed, first pass:

- Tree-sparse Hessian: every contact here is against the world, so H = M + J'DJ has M's tree
  sparsity. It is built in M's sparse rows and factored with the parallel tree L'DL (dense
  Cholesky stays as the fallback, `TREE_H`). Rows are processed in sequence, one Jacobian entry per
  lane, the other entries fetched by SIMD shuffle, Hessian entries accumulated in registers.
- Result: geas variant 0.34M -> 0.42M steps/s, raw 0.74M -> 0.79M at 16,384 worlds; all checks PASS.

What the measurements say about the rest (geas variant, 29 rows, 3 iterations):

- Not the barriers: device-memory vs threadgroup-only barriers give the same speed.
- Partly occupancy: the full-step kernel holds 4.5 KB of threadgroup memory per world (7 worlds
  per GPU core). Padding it to 8.6 KB (3 worlds) and 16.8 KB (1 world) gives 0.25M and 0.15M, so
  speed grows with worlds per core but well short of linearly (2.8x from 1 to 7).
- The rest is the solver's per-world working set in device memory (29 rows x 28 floats plus about
  1.6K floats of solver state, read many times per iteration), which does not stay in cache.

Next (phase 2 proper): a solver kernel of its own in the same command buffer, with a compact
working set: dof friction-loss rows handled as per-dof diagonal terms (no Jacobian row), contact
rows stored only on their 11-dof chain, the solver vectors in threadgroup memory, and the
line-search evaluations fused. Target: the solver below the smooth part's cost per step.

### Split step (15 Dec 2026, evening)

`geas_pre` (kinematics through constraint rows, 4.4 KB threadgroup memory) and `geas_post` (Newton
solve and integration with the solver's whole working set in threadgroup memory, 3.9 KB; only
Jacobian rows and M read from device memory), dispatched back to back in one command buffer per
sub-step (`Gpu::with_kernels`, `run_seq`). Friction-loss and limit rows use a single-dof shortcut.
`full_check --split`, also in `geas validate`.

The checks now use the walking env's solver options (10 iterations, 20 line-search steps, as in
geas-core's load_and_prepare); before this they used the XML's 100 / 50.

| 16,384 worlds | Single kernel | Split | CPU (12 cores) |
|---|---|---|---|
| raw (21 rows, 1 iteration) | 0.79M | 0.96M | 0.52M |
| geas (29 rows, 4 iterations) | 0.42M | 0.62M | 0.39M to 0.42M |

Profile of the split step (geas): `geas_pre` alone runs at 3.0M steps/s, so the solver kernel is
about 80% of the step. Ruled out as its main cost, by measurement: barrier type, Jacobian reads
from device memory (single-dof shortcut: no change), the Hessian build, and the number of
line-search evaluations (a float32-aware stop, `LS_REL` = 1e-5 of the starting slope, keeps the
1e-7 agreement and saves wasted evaluations, but the speed is unchanged). Next: a GPU profiler pass
(Xcode Metal shader profiler on a captured dispatch) to see per-line cost in `geas_post`, instead
of more guessing.

### GPU counters (Instruments, 15 Dec 2026)

`xcrun xctrace record --template 'Metal System Trace' --instrument 'Metal GPU Counters'` on the
split step (geas variant, 16,384 worlds), averaged over the speed phase:

| Counter | Rows in threadgroup memory (3.9 KB/world) | Rows in registers (1.4 KB/world) |
|---|---|---|
| Steps/s | 0.63M | 0.54M |
| Compute occupancy | 14% | 15% |
| ALU utilisation (F32 part) | 28% (5%) | 32% (4.5%) |
| Buffer load utilisation | 6% | 7% |
| Threadgroup load utilisation | 4% | 2.6% |
| Register spills | none | none |

Reading: nothing is saturated; the solver is latency-bound at low occupancy, and most issued
instructions are not float maths (addressing, control flow, SIMD reductions and shuffles). Cutting
threadgroup memory to 1.4 KB did not raise occupancy: the solver kernel is register-bound, and
holding the rows in registers raised register use (and added shuffle work), so that version is
slower and was not kept (kept at /tmp/gv/msl_split_regrows.txt on the Mac for reference).

Next: lower the solver kernel's register pressure (smaller live state in the line search, no
per-lane arrays, simpler control flow; check each change with the counters), and try more than
one world per SIMD group for the parts that use few lanes.

### Register pressure (16 Dec 2026, early morning)

Proxy: the pipeline's maximum threads per threadgroup (fewer registers per thread allow more).
Stubbing out parts of `geas_post` one at a time: line search 576 -> 640, Hessian build 576 -> 704,
whole Newton solve 576 -> 1024.

- Hessian build accumulates in threadgroup memory, one owner lane per entry, instead of a
  per-lane register array: 576 -> 704 threads, 0.64M -> 0.70M steps/s (geas variant, 16,384
  worlds); raw 0.97M -> 0.98M. Checks unchanged (one-step qpos 9e-8).
- Line search: candidate points as plain values and both bracket updates decided before the new
  evaluations (same result as MuJoCo's order): no change in the proxy (704). With the line search
  stubbed out the proxy is 832, so the remaining pressure is in the inlined evaluation.

### Line search and row storage (16 Dec 2026, morning)

- Line-search bracket points in threadgroup memory (uniform values): register proxy 704 -> 832.
- Small row fields as bytes (state, type, dof, sign): threadgroup memory 3.9 KB -> 3.3 KB.
- Speed unchanged (0.68M to 0.70M steps/s, geas variant). Marking helpers noinline is worse (576).

So the solver kernel is no longer limited by one resource we can relieve in small steps. What
remains is the length of its dependent chain per world: the tree factorisation and solves go one
dof at a time (about 20 steps each, several solves per Newton iteration), plus the line-search
reductions. Next ideas, in order: level-scheduled tree solves (the two legs and the head are
independent below the floating base, so about 11 levels instead of 20 dofs), fewer reductions per
line-search evaluation, then the like-for-like humanoid benchmark against the lucidrains engine.

## Primitive collisions and the humanoid benchmark (17 Dec 2026)

Ported from MuJoCo 3.17 (`engine_collision_primitive.c`): plane-sphere, plane-capsule (two contacts,
tangent = capsule axis), plane-box (up to four corners), sphere-sphere, sphere-capsule and
capsule-capsule (`mjc_segWeights`, two contacts when parallel). Pairs can now be between two moving
bodies: J = jac(body 2) - jac(body 1), diagApprox uses both bodies' inverse weights, each contact
has its own normal and frame (`mju_makeFrame`, including the given tangent). `<contact><exclude>`
is honoured; explicit `<pair>` entries are rejected for now.

Contacts go into one list per world in pair order (prefix sum across the 32 lanes), capped at CMAX
(the sum of each pair's maximum, at most 64; `GEAS_CMAX` overrides). Overflow is counted per world
and reported by the checks. When any pair has two moving bodies the Hessian is dense
(`TREE_H 0`) and the single-kernel step `geas_step_c` is used; the dense J'DJ now accumulates in
registers like the tree-sparse one (one coalesced Jacobian read per row, factors by SIMD shuffle).

The checks match contacts by geom pair and position (MuJoCo's narrowphase order differs from our
pair order) and compare rows contact by contact. The MuJoCo humanoid (DeepMind, Apache 2.0) is in
`crates/geas-gpu/models/` and `geas validate` now runs three humanoid checks (12 checks, all PASS).

Humanoid, 1,024 random states (torso height 0.1 to 1.3 m, random joint offsets, 25% tumbled):

| Check | Result |
|---|---|
| Contacts | 1,024 worlds, all contacts matched (plane-capsule 8,893, capsule-capsule 571, plane-sphere 79, sphere-sphere 55, sphere-capsule 34) |
| Contact points and depths | max 8.3e-7 m |
| Jacobian rows | max 7.7e-5 relative; 1.2e-4 for capsule pairs whose segment points are 0.4 mm apart (the float32 normal is ill-conditioned there) |
| R, aref | 5.5e-4, 8.7e-4 relative |
| Solver qacc (cold start) | median 2.7e-6, p99 1.1e-5 relative |
| Iterations | GPU 5.7 vs MuJoCo 5.3 cold; warm start 1.25 vs 0.01 (float32 cannot reach tolerance 1e-8 when started at the answer) |
| One step | qpos median 3.7e-7, p99 3.3e-6 |
| 500-step fall, 256 worlds | root position median 1.6e-4 m apart (chaotic fall), final height equal to 0.2 mm |

### Speed: Geas vs mujoco_warp (lucidrains MLX) vs MuJoCo C, humanoid, M2 Max

Same model and options (Euler, eulerdamp off, Newton, pyramidal, 10 iterations, 20 line-search
iterations, all geoms colliding). Geas measured from the lying state after the fall (37 rows per
world); mujoco_warp measured over a 400-step run from the default pose (it falls in that time).

| Worlds | Geas GPU | mujoco_warp MLX | MuJoCo C, 12 threads |
|---|---|---|---|
| 4,096 | 0.33M steps/s | 1.95M | 0.35M |
| 16,384 | 0.34M | 2.43M | 0.33M |

We are about 7x behind on this robot. Why: the dense single kernel holds 10 KB of threadgroup
memory per world, so only 3 worlds (96 threads) fit on a GPU core; with 32 lanes on a 27-dof robot,
most of the solver is a chain of dependent steps (column-by-column Cholesky in device memory, line
search reductions), and with so few threads per core nothing hides the memory latency. One solver
iteration costs about 0.5 ms of a core's time per wave of worlds. mujoco_warp runs one thread per
world for most of its kernels, so a core has hundreds of worlds in flight. Lowering CMAX to 32
(7.9 KB) gave 0.32M; moving the dense J'DJ into registers took 0.25M to 0.34M. Neither changes the
picture.

What would close the gap, in order of expected gain:
1. Smaller teams (the 8-lane setting already decided): four worlds per SIMD group, so four times
   the worlds per core, and lanes that are actually busy (27 dofs, about 40 rows).
2. A dense split path like the tree one: Hessian and factor in threadgroup memory, a right-looking
   Cholesky with rows owned by lanes, fewer device round trips per Newton iteration.
3. Cut threadgroup memory per world: contacts and rows compacted, CS and KS overlapped once
   kinematics is done.

## Team size setting and smaller per-world memory (17 Dec 2026)

**Team size (lanes per world) is now a setting:** `GEAS_TEAM=32` (default), 16 or 8. Kernels are
generated with `LANES` = team size and rewritten by `msl::teamify` (applied when a source is
compiled): each threadgroup is one SIMD group holding 32 / team worlds, `w` and `lane` come from
the thread index, and every threadgroup variable becomes one per team. Reductions go through
`team_sum` (SIMD butterfly inside the team, then the team's first lane's value is broadcast: the
butterfly can leave lanes with differently rounded sums, which made lanes of one world take
different branches) and `team_prefix`. Loops that used one lane per item (tree levels, ancestor
rows in the L'DL factor and solve, Cholesky columns) now stride by the team size. The SIMD-shuffle
Hessian builds are used only with 32 lanes. `geas validate` passes all 12 checks at 32, 16 and 8.

**Contact list and row bookkeeping moved to device memory** (they sit after each world's constraint
rows in the efc scratch), and per-pair friction is read from its device buffer instead of being
copied to threadgroup memory. Threadgroup memory per world: humanoid 10.0 KB to 4.9 KB, microDuck
pre kernel 4.6 KB to 3.9 KB. Same states, 16,384 worlds:

| | Before | After |
|---|---|---|
| Humanoid (37 rows, 5 iterations) | 0.34M steps/s | 0.52M |
| microDuck split step, servos holding a pose | 0.96M | 1.29M |
| microDuck split step, training setup | 0.69M | 0.78M |

**Team size results (16,384 worlds; the fall ends in a different pose per build, so rows differ):**

| Lanes per world | Humanoid | microDuck hold | microDuck training |
|---|---|---|---|
| 32 | 0.52M | 1.21M | 0.72M |
| 16 | 0.28M | 1.11M | 0.62M |
| 8 | 0.22M | 0.95M | 0.49M |

Smaller teams are slower on both robots. Threadgroup memory per world does not change with team
size, so the worlds resident per core stay the same while each lane does more serial work. With the
humanoid's whole state moved to device memory (0 bytes of threadgroup memory, an experiment, not
kept), 32 lanes gave 0.55M and 8 lanes 0.57M: once memory is not the limit, team size makes little
difference. The earlier counters (14 to 15% occupancy, no saturated unit) point at register
pressure from one large kernel per step. 32 stays the default; the setting stays for robots where it
helps, picked per robot by `geas bench` later.

Next lever: occupancy, not lanes. Split the humanoid step into several smaller kernels (kinematics
and rows, then Newton iterations in their own kernel with a small register footprint), and measure
counters per kernel. A GPU counter capture of the humanoid kernel hung in xctrace on this run and is
still to do.

## Humanoid kernel split (17 Dec 2026)

`geas_pre` + `geas_post` now also run when the Hessian is dense (self contacts): `geas_post` runs
the device-memory Newton solver, then integration with the tree factor in the Hessian's slot (the
implicit diagonal has its own solver vector, `V_HD`, so Newton no longer overwrites it).
`solve_prepare` now factors M and solves qacc_smooth in threadgroup memory and copies the results
out (the device-memory L'DL was the largest single cost of `geas_pre`), and builds the dense M by
scattering the sparse entries instead of searching ancestors per entry; `geas_step_c` restores M
from `SOL_MS` before integrating. `geas validate`: 13 checks, all PASS (new: humanoid split step).

Speed benchmarks now start from MuJoCo's state after the drop test (world 0), so every build is
timed from the same state; the GPU's own end state varies with rounding.

Humanoid, same start state, M2 Max (other apps open; about plus or minus 5% run to run):

| Worlds | Single kernel | Split | mujoco_warp MLX | MuJoCo C, 12 threads |
|---|---|---|---|---|
| 4,096 | 0.52-0.53M | 0.62M | 1.95M | 0.33-0.36M |
| 16,384 | 0.54-0.56M | 0.69M | 2.43M | 0.35-0.36M |

Where the time goes (each kernel timed alone, stubs removed one part at a time, 16,384 worlds):

| Part | Time per world-step |
|---|---|
| `geas_pre` total (was 0.54 us before this change) | 0.44 us |
| kinematics incl. composite inertia and mass matrix | 0.085 us |
| velocities, bias forces, passive forces | about 0.06 us |
| collisions (161 pairs) and constraint rows | 0.115 us |
| `geas_post`, warm start through the first Hessian | 0.40 us |
| of which dense Cholesky factor (device memory) | 0.13 us |
| of which J'DJ build | 0.09 us |
| each Newton iteration | about 0.17 us |
| integration (tree factor and solve) | 0.09 us |

GPU counters (Instruments, split step): compute occupancy 13-14%, ALU 20%, F32 under 4%, buffer
reads 15%. `geas_pre` alone: occupancy 10% (its 4.9 KB of threadgroup memory per world allows about
6 worlds per core).

Tried and rejected (same-state A/B runs):
- Cholesky with rows in registers, fully unrolled: post 0.40 us -> 0.56 us (more registers, lower
  occupancy for the whole kernel).
- Right-looking Cholesky with rows in device memory and SIMD shuffles: slower than left-looking.
- Shuffle-based forward/back substitution, three reductions instead of six in the line search:
  no measurable change.
- More SIMD groups per threadgroup (`GEAS_TGS` 2 or 4): within noise.
- One thread per world for the solver kernel (`GEAS_POST_TEAM=1`, kernels can now be compiled from
  separate sources with their own team size): 0.17M at 4,096 worlds, 3x slower. With our
  world-after-world memory layout, the 32 threads of a SIMD group read 32 far-apart addresses.

Next levers, largest expected gain first:
1. World-major layout (all worlds' copy of a value side by side) with one thread per world for the
   solver, the mujoco_warp way: coalesced reads and no idle lanes. Large rewrite of the solver data
   layout.
2. Hessian and Cholesky factor in threadgroup memory in `geas_post` (shorter latency per step of the
   serial factor), weighed against the occupancy cost of 2.9 KB more per world.
3. `geas_pre` state (KS, DS) in device memory to lift its 10% occupancy.

## Storage experiments and what mujoco_warp's MLX engine actually does (16 Dec 2026)

**Hessian and factor in threadgroup memory** in the dense `geas_post` (commit 9a85542): humanoid
0.60M -> 0.70M at 4,096 worlds, 0.66M -> 0.77M at 16,384 (same start state, alternating runs).

**All solver row state in threadgroup memory** (the tree post's layout extended to dense robots,
`DENSE_DEV=0`): 8.1 KB per world with a 96-row cap, 12.6 KB with the current cap. Slower on the
humanoid (0.50M), and a 96-row cap overflows on 3.5% of the extreme random check states. Kept as
an option, off by default.

**Packed Jacobian rows** (timing emulation: Jx, J'f and J'DJ over 11 dofs instead of 27): no
measurable change. The solver is bound by chains of dependent steps, not by how much row data it
reads.

**mujoco_warp's MLX engine** (lucidrains fork, `mujoco_warp/mps`, Apache 2.0), measured on this
Mac, humanoid, 16,384 worlds, 400 steps from the default pose:

| Variant | Design | Steps/s |
|---|---|---|
| v2 | two kernels: dynamics, then a 32-lane cooperative solver | 1.04M |
| v3 (default) | one fused 32-lane kernel per world, everything in threadgroup memory | 2.36M |

v3 keeps the whole step in about 9.1 KB of threadgroup memory per world (a pool reused from stage
to stage), stores no Jacobian rows (contact rows are a frame and a point; Jv comes from body
velocities, J'f from per-contact force vectors projected onto each dof, J'DJ from each contact's
support dofs), caps rows at 117 for the humanoid, uses a tree/chain-banded Hessian layout, and
flattens loops so every lane runs the same iteration count. Its two-kernel design (v2) is about
where Geas's split step is (0.77M vs 1.04M); its fused design is 2.3x faster than its own
two-kernel design.

So the route to parity is a fused all-threadgroup step with on-the-fly contact Jacobians, not a
world-major layout and not one thread per world (both measured slower here).

## Fused one-kernel step, first version (16 Dec 2026)

`geas_step_f` (`msl_fused.metal.txt`, `full_check --fused`): the whole step in one kernel with
every per-world array in threadgroup memory and no stored Jacobian rows.
- J x: body velocities (cdof-weighted sums along each body's dof chain), then each contact row's
  direction dotted with the point-velocity difference.
- J' f: each contact's force vector, projected onto every dof whose chain holds exactly one of the
  pair's bodies (shared dofs cancel).
- J'DJ: each contact's Jacobian on its support dofs (the dofs in exactly one chain), then all
  support pairs into a dense lower-triangle Hessian. Cholesky in threadgroup memory.
- Row list by prefix sums, single-dof rows added lane-parallel, M x from the sparse rows with
  per-dof reverse-entry tables.

Correct on both robots (two new `geas validate` checks, 15 in all, all PASS): duck one-step qpos
4.7e-8, 500-step drop 2e-7 m median; humanoid one-step qpos p99 3e-6.

Not fast yet (16,384 worlds, same start states):

| | Split step (current default) | Fused |
|---|---|---|
| microDuck, servos holding a pose | 1.24M | 0.57M |
| microDuck, training setup | 0.64M | 0.33M |
| Humanoid, contact cap 64 (23 KB per world) | 0.77M | 0.16M |
| Humanoid, contact cap 24 (15.5 KB per world) | | 0.31M |

Cost per stage (each stage repeated 4 times inside the kernel; the extra time per repeat):
Hessian build plus Cholesky about 0.9 us each (one or two per step), Cholesky solves 0.17 us
each, `st_kin` 0.28 us, all J x 0.15 us, all J' f 0.14 us, collisions 0.04 us, rows 0.03 us; total
3.3 us per world-step. With 2 worlds per core, every serial step's latency is exposed, so the
work is now to shorten the chains of dependent steps (mujoco_warp's v3 calls these out: one-wave
subtree sums, barrier-free solves, a chain-banded Hessian) and to cut memory to about 9 KB.

Tried and rejected inside the fused kernel: right-looking Cholesky with rows in registers
(0.31M -> 0.26M) or in threadgroup memory (0.29M); kept: shuffle-based substitution (+3%), and the
fence change (device-memory fences dropped from threadgroup-only code paths is still to do: +6% in a
test).

### Fused step tuning, round 1 (16 Dec 2026, 09:50 IST)

**Threadgroup memory budget is about 64 KB per GPU core on the M2 Max**, not 32 KB (32 KB is the
per-threadgroup limit). Padding experiments: humanoid at 15.5 / 17.6 / 21.7 / 27.8 KB per world
ran 0.37 / 0.29 / 0.19 / 0.19M steps/s (4 / 3 / 2 / 2 worlds per core); the duck at 9.2 / 10.8 /
12.8 KB ran 0.65 / 0.55 / 0.45M (7 / 6 / 5 worlds), and 7.0 and 8.0 KB ran the same 0.86M (a cap of
about 8 worlds per core from registers). The humanoid crosses to 6 worlds per core between 10.2 and
10.7 KB.

Changes (all checks pass, 15 in `geas validate`):
- Tree L'DL (used by every kernel): flat per-row update lists so lanes share the elimination
  evenly, and a barrier-free solve with x in registers and SIMD shuffles. This also sped up the split
  step: duck training setup 0.64M -> 0.78M, servos holding 1.24M -> 1.33M.
- Fused: balanced right-looking Cholesky (flat trailing-triangle lists), packed lower-triangle
  Hessian, friction-only R and frictionloss, solver scratch pooled into kinematics arrays that are
  dead during the solve, aref kept in the force array until the warm start (one J product fewer),
  frictionloss read from device memory.

| 16,384 worlds | Split (default) | Fused, start of the day | Fused now |
|---|---|---|---|
| microDuck, servos holding | 1.33M | 0.57M | 0.84M |
| microDuck, training setup | 0.78M | 0.33M | 0.55M |
| Humanoid, 16-contact cap (10.2 KB) | 0.78M | | 0.55M |

Cost per stage now (humanoid, 1.74 us per world-step): Cholesky about 0.31 us per factorisation,
st_kin 0.22, line search 0.19 per step, Hessian build 0.18, Cholesky solves 0.16, L'DL of M 0.14,
M x 0.12, collisions and rows 0.10, J' f 0.10, J x 0.09. No single stage dominates; mujoco_warp's
fused step spends about 0.42 us per world-step in total, so every stage needs to get about 4x
shorter. Tried without gain: one barrier per Cholesky column, three instead of six reductions per
line-search point.

### Fused step tuning, round 2 (16 Dec 2026, 11:00 IST)

**Threadgroup memory is allocated in 2 KB steps, 64 KB per core.** Every padding measurement fits
worlds per core = floor(64 KB / round_up(size, 2 KB)): duck 8.0 / 9.2 / 10.8 / 12.8 KB -> 8 / 6 / 5 /
4 worlds; humanoid 9.2 / 9.3 / 10.2 KB all 6 worlds, 10.7 KB 5. So the useful size targets are 8 KB
(8 worlds), 10 KB (6), 12 KB (5); anything in between buys nothing. Pooling every solver vector into
dead kinematics arrays and byte-sized indices took the humanoid to 9.2 KB, still 6 worlds and 4%
slower from the extra copies: reverted.

Kept (each measured against the previous build from the same states, best of 23 launches):
- CRB pass with one lane per (body, component): duck +4%.
- Tree-sparse Hessian with the flat L'DL when no off-tree contact row is active: humanoid +6%.
- Bounding-sphere test before building geom rotations in `collide_pair` (MuJoCo's rbound check;
  helps every kernel): humanoid +5%.
- `ld_solve` with uniform ancestor bit masks instead of per-lane table lookups: +3%.
- Line-search bracket points in registers: +1.5%.

Tried and reverted: `M x` by SIMD shuffle (-6%), Hessian support pairs by SIMD shuffle (-4%), one
barrier per L'DL row (-3%). Barriers are cheap here; per-lane lookups into constant tables and long
chains of dependent threadgroup loads are what cost.

Median speed, 16,384 worlds:

| | Split (default) | Fused |
|---|---|---|
| microDuck, training setup | 0.95M | 0.63-0.68M |
| Humanoid, lying (16-contact cap) | 0.70-0.76M | 0.56-0.58M |
| Humanoid, 400 steps from the default pose (mujoco_warp's bench: 2.36M) | 0.65M | 0.54M |

## Tuning round 3: rows in device memory, 8 KB humanoid (16 Dec 2026)

- Per-body dof-chain bit masks in place of the `DOF_PARENT` chain walk and the `ANCD` lookups:
  humanoid -1 to -6%, duck +5%. Neutral overall, reverted.
- The four per-row arrays of the fused step (jaref, jv, force, D) moved to device memory (the
  `efc` buffer, `FX_DEVROWS 1`, device-ordered barriers); row type derived from the row index
  (friction rows, then limits, then contacts) instead of stored; dof/contact index and first-row
  index in bytes where the model allows. Humanoid fused footprint 10.2 KB -> 8,176 bytes, so 8
  worlds per core instead of 6; duck 5.9 KB.

A/B, best of 23 launches, 16,384 worlds:

| | Before | Rows in threadgroup, small indices | Rows in device memory (kept) |
|---|---|---|---|
| Humanoid, lying, 16-contact cap | 0.67-0.73M | 0.68-0.71M | 0.85-0.91M (+25-30%) |
| microDuck, training setup | 0.81M | 0.79-0.86M | 0.96M (+19%) |

Same-session medians, 16,384 worlds (this session ran faster overall than earlier ones):

| | Split | Fused |
|---|---|---|
| Humanoid, lying | 0.83M | 0.74M |
| Humanoid, 400 steps from the default pose | 0.96M | 1.03M |
| microDuck, training setup | 0.78M | 0.71M |

mujoco_warp MLX v3 measured in the same session: 2.48M on the 400-step humanoid run, so the gap is
now 2.4x. Next: shorter dependent chains (kinematics, L'DL, Cholesky, line search).

## NVIDIA reference: MuJoCo Warp on an A100 (16 Dec 2026)

MuJoCo Warp 3.17 (`mujoco-warp` from PyPI, warp-lang 1.19, CUDA graphs) with `mjwarp-testspeed`,
400 steps, `--overflow_behavior continue` (a few humanoid worlds hit the line-search cap), on a
JarvisLabs A100 PCIe 40 GB (instance created, run, deleted; about Rs 7). Raw output:
`runs/jarvis-mjw-a100/testspeed_out.txt`.

| Scene | 4,096 worlds | 16,384 | 32,768 | 65,536 |
|---|---|---|---|---|
| Humanoid (same file and options as Geas), default pose | 2.27M | 3.65M | | 4.21M |
| microDuck scene_walk.xml, STAND keyframe, 10 / 20 solver | 1.60M | 3.03M | 3.41M | out of memory |
| microDuck scene_walk.xml, STAND keyframe, XML defaults 100 / 50 | 1.55M | 3.04M | | out of memory |

For scale: Geas fused on the M2 Max, same humanoid run, 1.03M at 16,384 worlds; mujoco_warp MLX on
the M2 Max 2.48M.

## Shorter chains, first attempts (16 Dec 2026)

- Level-scheduled L'DL (rows of equal height eliminated together, one lane per target entry;
  15 steps instead of 27 on the humanoid, 11 instead of 20 on the duck): humanoid -5 to -14%,
  duck neutral. Reverted: the per-lane contribution loops are uneven and read constant tables
  lane by lane, which costs more than the shorter chain saves.
- Team size re-checked on the fused step at 8 KB: 32 lanes 0.86M, 16 lanes 0.61M, 8 lanes 0.43M
  (humanoid, best of 23). 32 stays the default.
- Stage profile at 8 KB (humanoid lying, best of 23, total about 1.17 us per world-step): Hessian
  build and factor 0.24, L'DL prepare 0.12, line search 0.09, kinematics 0.085, contacts and rows
  0.08, J' f 0.06, M x 0.055, J x 0.05, body velocities 0.013, Cholesky solves ~0.
- Both engines now run 32 lanes per world at 6 to 8 worlds per core, so mujoco_warp v3's 2.4x lead
  is per-instruction cost. Next: time v3's stages the same way and compare stage by stage.

## mujoco_warp's real design: v4, two kernels with a compact workspace (16 Dec 2026)

The 2.4M to 2.5M humanoid figure from lucidrains' MLX engine is not its fused v3 kernel: above 192
worlds the engine runs **v4**, two kernels per step (`step_source_v4_pair` in `fused.py`):

- K1 (kinematics, collisions, rows): 16 lanes per world, 2 worlds per 32-lane threadgroup for the
  humanoid. Each lane handles one geom pair in registers and writes straight into a compact
  per-world workspace in device memory (735 floats for the humanoid: M, qacc_smooth, cdof, root
  coms, limit rows, per-row D and aref, per-contact point, frame and pair/row index). No Jacobian
  rows. Contacts capped at 12 and rows at 69 on robots with nv <= 32.
- K2 (solver, integration): 32 lanes per world, about 3.6 KB of threadgroup memory; Newton with the
  Hessian rebuilt only when row states change, three line-search points per pass, `simd_sum`
  reductions. For contacts against the world the Hessian is built in spatial form (a 6x6 per
  contact, summed per dof over its chain).

Timed kernel by kernel on the 400-step humanoid run (sync after each kernel, 16,384 worlds):

| | Front half | Back half | Whole step |
|---|---|---|---|
| lucidrains v4 | K1 0.136 us per world-step | K2 0.328 | 0.40 (2.5M steps/s) |
| Geas split | geas_pre 0.395 (writes full Jacobian rows; also builds and factors M) | geas_post 0.572 | 1.10 |
| Geas fused | about 0.2 (kinematics, contacts, rows) | about 0.8 | 1.02 |

Inside `geas_pre`: collisions and rows 0.136, M factor prep 0.089, kinematics with M 0.072,
velocities 0.036. 8 or 16 lanes for `geas_pre` and a 12-contact cap did not help the split step.

Ported and measured: the spatial Hessian for world contacts in the fused step (`F_SPATIAL_H`).
Always on: humanoid 400-step run +2 to +13%, lying humanoid (16 contacts) -5 to -9%, duck neutral;
used only when the world contacts fit one chunk: lying -2 to -5%, 400-step run -1 to +7%. Kept in
the source, off by default.

Conclusion: the gap is the back half (our solver part about 2.4x their K2) and the single-kernel
layout. The next port is v4's shape: a fused-style front kernel writing a compact workspace (no J
rows, contact frames and per-row D/aref only) and a solver kernel with a small threadgroup
footprint, each with its own lanes per world and occupancy.

## v4-shape step: two kernels with a per-world workspace (16 Dec 2026)

Why: padding lucidrains' K2 from about 3.6 KB to about 8 KB of threadgroup memory per world slows it
from 0.305 to 0.692 us per world-step (0.793 at 10.2 KB). Its speed is mostly worlds per GPU core,
so our solver had to leave the 8 KB fused kernel.

`full_check --v4` (also `geas validate`, both robots, all PASS):

- `geas_fa` (compiled with `FA 1`): kinematics, RNE, forces, M and its L'DL factor (factored in place
  after M is saved), qacc_smooth, collisions and rows. Contacts are written by the collision pass
  straight into the workspace. Its FX has no solver vectors, Hessian or row states.
- Workspace per world, in the efc buffer after the four row arrays: M, its factor, cdof, subtree
  coms, qacc_smooth, smooth force, implicit diagonal, qvel, friction-row R and frictionloss,
  contact points/frames/distances, contact pair and first row, row sign and dof, counts.
- `geas_fb` (compiled with `FB 1`): Newton and integration. M, cdof, coms, contacts and friction-row
  data are read from the workspace through macros (KM, KCD, KSC, XCP, XCF, XCDS, XR, XFL); the
  threadgroup memory holds a prefix of KS (qpos, arm, scratch: KS fields reordered so the prefix is
  enough) and of DS (qvel, fsm, qacc), and FX without contacts (qacc_smooth also from the
  workspace, so 7 solver vectors).

Threadgroup memory per world: humanoid `geas_fa` 5,056 B, `geas_fb` 4,000 B (fused 8,176); duck
4,000 B and 2,672 B (fused 5,856).

Same-session medians, 16,384 worlds (two rounds, steps/s):

| | Split | Fused | v4 shape | lucidrains v4 |
|---|---|---|---|---|
| Humanoid, 400 steps from the default pose | 0.85-0.95M | 0.89-1.04M | 1.43-1.44M | 2.53M |
| Humanoid, lying, 16-contact cap | 0.74-0.77M | 0.72-0.75M | 1.06-1.16M | |
| microDuck, training setup | 0.76-0.81M | 0.63-0.73M | 0.87-0.96M | |

Gap to lucidrains on its own benchmark: 1.8x (was 2.4x with the fused step). Kernel by kernel on the
400-step run before the front-kernel trim: `geas_fa` 0.34 us per world-step (their K1 0.12-0.14),
`geas_fb` about 0.41 (their K2 0.31-0.33). Next: the humanoid front kernel under 4 KB (M straight
to the workspace), its lanes per world (theirs uses 16), and making v4 the default step.

## v4 shape as the default, and Euler without a second solve (16 Dec 2026, afternoon)

- `full_check` runs the v4-shape step when no step is named; `--single` keeps the first single
  kernel (its validate checks pass `--single`). 17 validate checks, all PASS.
- Euler with eulerdamp disabled: MuJoCo's `mj_EulerSkip` advances with the solver's qacc; we used
  to factor M again and re-solve (with a zero damping diagonal). Both kernels now skip it.
  Humanoid 400-step run 1.44M -> 1.56-1.59M steps/s, lying 1.09-1.16M -> 1.17-1.24M; humanoid
  one-step qpos p99 1.8e-6 against MuJoCo. The duck's training setup (implicitfast) is unchanged.
- Tried, no gain: front kernel with 16 or 8 lanes per world (`GEAS_FA_TEAM`: 1.35M and 1.19M vs
  1.46M at 32); contact cap 12 instead of 16 (same speed).
- Front kernel profile (humanoid, 400-step run, ~0.28 us per world-step): kinematics with
  composite inertias and M 0.068, contacts 0.032, velocities/RNE/forces 0.028, rows 0.020; the
  rest is the M factorisation, qacc_smooth and workspace writes.

Same session: Geas 1.58M humanoid steps/s (12-thread MuJoCo C 0.34M, 4.6x), lucidrains v4 2.54M:
gap 1.6x. Duck training setup 0.95M.

## Front kernel under 4 KB and one-wave kinematics (16 Dec 2026, afternoon)

- `st_kin_m` writes the mass matrix to a given pointer; the v4 front kernel passes the workspace,
  leaves M (the last KS field) out of its threadgroup memory and factors M in KS.U + KS.cin, which
  are free between `st_force` and the rows (`FA_MDEV`, on when NM <= NB * 22). Humanoid front
  kernel 5,056 -> 4,080 bytes (4 KB bracket); duck 4,000 -> 3,408 (no bracket change, speed equal).
  Humanoid 400-step run 1.58M -> 1.79-1.82M steps/s.
- `KIN_ONEWAVE` (on): subtree centres of mass and composite inertias in one wave from per-body
  subtree lists (`SUB_PTR`/`SUB_IDX`), mujoco_warp's approach, instead of level-by-level passes;
  composite inertias summed in registers per dof straight into the mass-matrix rows. Front kernel
  alone, best of 23: humanoid +5% (0.183 us per world-step), duck +1%. Whole-step medians move
  within noise.

Same session, three rounds, 16,384 worlds: humanoid 400-step 1.71-1.84M (12-thread MuJoCo C
0.31-0.35M, about 5.4x), lying 1.31-1.40M, duck training setup 0.91-0.96M; lucidrains v4
2.52-2.56M. Gap on its benchmark: about 1.4x (1.6x before these two changes, 2.4x this morning).
17 validate checks PASS.

## Stage-by-stage against mujoco_warp's solver kernel (16 Dec 2026, afternoon)

Same method on both solver kernels (one stage repeated 4 times, 400-step humanoid run; the
numbers overlap because repetition changes register use, so they rank stages, they do not add up):

| Extra cost per world-step (us) | Geas `geas_fb` | lucidrains K2 |
|---|---|---|
| J x | 0.113 | 0.024 |
| Hessian build + factor | 0.185 | 0.107 |
| M x | 0.089 | 0.051 |
| J' f and gradient | 0.061 | 0.023 |
| Hessian solves | 0.049 | 0.047 |

Ported and measured (best of 23, three rounds), both kept in the source and off by default:
- `F_JV_CONTACT`: J x one lane per contact, one point velocity for all pyramid rows (their
  form): humanoid 400-step -4%, lying -4 to -7%.
- `F_BV_CSR`: body velocities from a flat per-body chain list (`BCH_PTR`/`BCH_IDX`) instead of
  the parent walk: humanoid -1 to -5%, duck -1 to -5%.

Occupancy is now the same as theirs. Pipeline limits, compiled on this Mac: their K2 704 threads
per threadgroup, 3,696 B; our `geas_fb` 512 threads, 4,000 B; their K1 384 threads, 6,112 B per
two worlds. Padding `geas_fb` by 112 B (into the 6 KB bracket) costs 22% (1.55M -> 1.21M), 8 KB
-46%: threadgroup memory binds at 4 KB, not registers, so both solvers run 16 worlds per core.
What remains is instruction-level cost inside the stages; the next tool is Xcode's per-line
shader profiler on a captured dispatch rather than porting their code shapes one by one.

## Xcode shader profiler on the solver kernel (16 Dec 2026, afternoon)

`GEAS_CAPTURE=path.gputrace` (with `METAL_CAPTURE_ENABLED=1`, `GEAS_CAPTURE_AT=n` picks the run_seq
call, `GEAS_CAPTURE_LIST=1` lists them) records one call into a GPU trace; Xcode replays it with
"Profile after replay" (needs the Metal Toolchain component: `xcodebuild -downloadComponent
MetalToolchain`). For readable per-line costs the long constant tables were split into short lines
(the editor wraps them otherwise). Trace: humanoid, 400-step run, call 132, 16,384 worlds x 4
sub-steps; `runs/gputrace/geas-v4-humanoid-b.gputrace` (657 MB, not committed).

The solver kernel `geas_fb` is 74% of GPU time (42.7 of 57.4 ms), the front kernel 26%. Inside
`geas_fb` (share of its time; Newton is 91.7%):

| Where | Share |
|---|---|
| `f_hessian` (build + tree L'DL), first build 21.3%, rebuild 14.7% | 28.8% |
| - `ld_factor` | 7.3% |
| - pair accumulation `x.H[E2/HI] += h` | 5.4% |
| - per-contact quadratic D values (every lane, device reads) | 4.2% |
| - support-dof u (cdof from the workspace) | 2.0% |
| `f_psearch` (line search; M x of the search 6.7%, J x 3.4%) | 15.1% |
| `f_mulM` (all calls; descendant entries 6.2%, ancestor entries 4.0%) | ~12% |
| `ld_solve` (Hessian solves and M\grad) | ~10% |
| `f_jtf` | ~8.7% |
| `f_jv` x2 at the warm start | 5.4% |
| `f_cons_update`, `f_peval` | 3.4%, 4.0% |

Acted on, A/B best of 23 (three variants against the current code): a per-contact prepass for the
quadratic D values (`F_DQ_PRE`) -5 to -7%; a precomputed Hessian index per support pair
(`PSET`/`SET_HT`/`SET_HD`, `F_HIDX`) -3 to -4% on the 400-step run, mixed elsewhere; both -5%.
Both off. The per-line shares charge memory stalls to the line that waits, so moving work around
moves the stall. What the profile does show: the Hessian (two builds and factorisations per step
at one Newton iteration) and the mass-matrix products (M read from the workspace) dominate; the
algorithmic saving MuJoCo uses, rank-one updates of the factor for rows that change state instead
of a full rebuild, is the next structural option.

## Rank-one Hessian updates (16 Dec 2026, 15:30 IST)

MuJoCo's Newton solver does not rebuild the Hessian when a few constraint rows enter or leave the quadratic zone; it updates the factor in place. Geas now does the same (`F_HUPD 1`, default on):

- `f_cons_update` records, per row, whether it entered (+1) or left (-1) the quadratic zone, in a new per-world workspace slice `WS_CHG` (threadgroup memory was full, so it lives in device memory).
- `f_hupdate` applies one rank-one update or downdate per changed row, with the row's Jacobian built on the fly in the free Mgrad scratch vector. Tree factor (L'DL): walk the row's dof chain from the deepest dof to the root, no fill-in. Dense factor (LL'): classic column-by-column update starting at the row's first dof.
- It falls back to a full rebuild when more than `F_HUPD_MAX` (8) rows changed, when a downdate loses definiteness in float32, or when a new contact row does not fit the tree layout.

Same session, best of 23, 16,384 worlds, 3 rounds:

| Scene | Rebuild | Rank-one updates |
|---|---|---|
| Humanoid, 400 steps from default pose | 1.54–1.57M | 1.55–1.57M (no change) |
| Humanoid lying | 1.60–1.64M | 1.61–1.62M (no change) |
| microDuck training setup | 1.32–1.33M | 1.40M (+6%) |

The threshold (2, 4, 8, 16, 64) makes no measurable difference. Correctness vs MuJoCo C is unchanged (humanoid one-step qpos p99 1.9e-6; duck p99 9e-8), and `geas validate` passes. The humanoid sees no gain because its contacts mostly come and go together, so the change count is usually large or the cost is dominated by the initial factorization and psearch.

## Line search: balanced M x and register-held rows (16 Dec 2026, 15:45 IST)

The line search already does one M x per Newton iteration. Two changes were tried, both kept in the code behind flags and switched off:

- `F_MULM_BAL`: generated term pieces so each lane sums a balanced slice of M x (rows split across spare lanes, combined with SIMD shuffles). The humanoid has 27 dofs on 32 lanes, so only 5 rows could be split and the longest piece stayed at 27 terms. The duck's longest piece dropped from 20 to 11 terms.
- `F_LS_REG`: each lane's constraint rows loaded into registers once per line search instead of re-read from device memory at every trial point. Costs registers: max threads per threadgroup 448 -> 384.

Same session, best of 23, 16,384 worlds, 4 to 5 rounds averaged:

| | Humanoid 400-step | Humanoid lying | microDuck |
|---|---|---|---|
| Neither (default) | 1.54M | 1.62M | 1.39M |
| Balanced M x | 1.53M (noisy) | 1.66M (+2%) | 1.35M (-3%) |
| Both | 1.59M (+3%) | 1.65M (+2%) | 1.36M (-2%) |
| Register rows alone | 1.56M | 1.62M | 1.25M (-10%) |

Finding: shortening the critical path did not help even where it worked (duck, 20 -> 11 terms, yet slower). With 16 worlds per GPU core, other worlds hide one world's latency, so the solver is bound by total instructions and memory reads, not by dependent chains. This explains why every "shorter chain" change since 12:30 has been neutral or slower. The remaining gap to mujoco_warp has to come from doing less total work per step (fewer loads and arithmetic in J x, the Hessian build and M x), not from reordering it.

## Constraint rows in threadgroup memory (16 Dec 2026, 16:10 IST)

mujoco_warp's solver kernel computes J x the same way we do; the difference was where data lives. It keeps jaref, jv and force in threadgroup memory and carries only 4 full-length solver vectors; ours kept the rows in device memory and carried 10 vectors.

Equal-occupancy test first: humanoid solver kernel with rows in threadgroup memory (5,344 B) vs rows in device memory padded to the same 5,344 B: 1.31M vs 1.16-1.17M, +13%. So rows in fast memory pay, as long as the kernel stays in its bracket.

Now (F_TGROWS, default on in the solver kernel): jaref, jv, force in threadgroup memory; D read from the workspace. For a robot whose kernel would leave the 4 KB bracket, a squeezed layout (F_TGSQ) brings it back:
- body velocities (only used inside J x) live in the force rows; contact forces (J'f) and the Hessian's support Jacobian in the jv rows;
- M*search shares Mgrad's slot; J'f is computed straight into grad (qfrc_constraint = Ma - fsm - grad when the implicit integrator needs it);
- fsm, row signs and row dofs are read from the workspace; aref is read from the workspace at the warmstart.

The host compiles the layouts and keeps the one in the smallest 2 KB bracket (tie: plain, then squeezed, then device rows; `GEAS_FB_LAYOUT=0/1/2` forces one). Humanoid at a 16-contact cap: squeezed, 4,016 B, 512 threads. Humanoid at its default cap: device rows, 5,840 B (unchanged). microDuck: plain, 3,456 B.

Same session, best of 23, 16,384 worlds, 3 rounds:

| | Old layout | New | Change |
|---|---|---|---|
| Humanoid 400 steps from default pose | 1.47-1.57M | 1.63-1.67M | +8% |
| Humanoid lying | 1.62-1.63M | 1.75M | +8% |
| microDuck training setup | 1.39-1.42M | 1.40-1.50M | +3.5% |

Medians, same session: Geas humanoid 400-step 1.81-1.90M, lucidrains mujoco_warp v4 2.54-2.55M: gap ~1.36x (was ~1.4x). Accuracy vs MuJoCo C unchanged; `geas validate` all PASS.

## Quick checks and J x re-timing (16 Dec 2026, 17:20 IST)

**Solver lanes per world** (front kernel at 32; `GEAS_TEAM` for the solver kernel). Best of 23, 16,384 worlds, 2 to 3 rounds:

| Lanes | Humanoid 400-step | Humanoid lying | microDuck |
|---|---|---|---|
| 32 | 1.55-1.67M | 1.71-1.74M | 1.40-1.46M |
| 16 | 1.23-1.26M | 1.36-1.37M | 1.18-1.25M |
| 8 | 0.94-0.95M | 1.06-1.07M | 1.02-1.04M |

32 stays. The test found a latent bug: `teamify` only rewrites threadgroup declarations whose line ends in `;`, and the squeezed layout's `dbuf` line had a trailing comment, so at 16 or 8 lanes two worlds in a SIMD group shared qvel/qacc. Fixed (comment on its own line); both robots correct at 32/16/8 lanes in every layout.

**More worlds** (best of 5): humanoid 400-step 1.54-1.60M at 4,096, 1.83-1.85M at 16,384, 1.88M at 32,768, 1.80-1.84M at 65,536; duck 1.04-1.08M, 1.24M, 1.26M, 1.01-1.15M. Saturated at 16k-32k; 65k is slower (duck -7 to -19%). Train at 16k-32k worlds.

**Stage costs now** (marginal cost from repeating one stage 4 times, µs per world-step): humanoid J x ~0.05 (0.113 before the rows moved to threadgroup memory), Hessian ~0.06, J'f ~0.04, whole step 0.58; duck J x ~0.07, Hessian ~0.06-0.08, J'f ~0.06, step 0.68.

**Per-contact J x** (`F_JV_CONTACT`, now one balanced pass over single-dof rows and contacts) vs per-row, 3 rounds: humanoid 400-step +3 to +7%, lying +2%; duck about -5%. Flat chain lists (`F_BV_CSR`): neutral. Default stays per-row (the duck is the training robot); `GEAS_JV_CONTACT=1` turns it on per robot. Picking such switches per robot by a short benchmark belongs in the training environment's tuning step.

With J x now about 8 to 10% of the step, precomputing per-contact frames in the front kernel could save at most about 4 to 5%; not done.

## MuJoCo Warp's solver start (16 Dec 2026, 17:50 IST)

Kernel timing, same session, µs per world-step: Geas front 0.187, solver 0.318 (alone), whole step 0.555; mujoco_warp K1 0.119, K2 0.313, whole step 0.393. The solvers were at parity; the gap was the front kernel plus the hand-off between kernels.

Reading lucidrains' v4 K1/K2: their front kernel never factors M or computes qacc_smooth (it writes only qfrc_smooth), and their solver starts from the warmstart qacc whenever there are rows and builds the Hessian straight away. DeepMind's MuJoCo Warp does the same (`_solve_init_dof`: qacc_warmstart if nefc > 0, else qacc_smooth). MuJoCo C 3.17 instead starts from the better of qacc_warmstart and qacc_smooth (engine_forward.c `warmstart`) and runs an M-only certificate before the Hessian (mj_solPrimal), which is what Geas did.

`F_MJW` (now the default) uses MuJoCo Warp's start: the front kernel skips the M factorisation, qacc_smooth and their workspace writes (270 floats per world); the solver skips the second J x, two constraint updates, an M x and the M-only solve; worlds with no rows still get qacc_smooth exactly (factored in the solver). MuJoCo C's start stays available: `--mjc-start` or `GEAS_MJW=0`, and `geas validate` checks both (19 checks, all PASS).

Accuracy vs MuJoCo C (humanoid random states): median and p99 unchanged (qpos p99 1.97e-6 vs 1.94e-6); the worst state grows from 5.9e-6 to 1.6e-3, where MuJoCo's choice of qacc_smooth would have started closer and the 10-iteration cap stops first. microDuck unchanged (p99 9.2e-8).

Same session, best of 23, 16,384 worlds, 3 rounds: humanoid 400-step 1.57-1.67M -> 2.09-2.11M (+27%), lying 1.71-1.77M -> 2.22-2.26M (+28%), duck 1.48-1.50M -> 1.59-1.67M (+10%). Medians: Geas humanoid 400-step 2.47-2.52M vs lucidrains mujoco_warp v4 2.54-2.55M: gap 1-3% (was 1.36x).

## After parity: kernel split, workspace diet, fused line search (16 Dec 2026, 18:00 IST)

Kernel timing with MuJoCo Warp's start (best of 11): front kernel 0.121 µs per world-step (mujoco_warp K1 0.119), solver alone 0.258 (K2 0.313 with sync overhead), whole step 0.413; about 0.034 µs is hand-off between the kernels.

Workspace diet (`F_DIET`, default on): the workspace carries only what the solver reads (implicit-damping terms only for implicit integration, friction R/loss only for friction rows, root centres of mass only, row sign and dof packed in one float, no qvel copy, rank-one change flags in registers). Same session, best of 23, 3 to 4 rounds: humanoid lying +2%, 400-step and duck within noise (duck 1.63M both ways over 4 rounds). Kept: same results, less memory traffic. So workspace traffic is not what the hand-off costs.

Fused three-point line search (`F_LS3`): MuJoCo's bracket step evaluates up to three points; evaluating them in one pass over the rows is exact but raised register use (max threads per threadgroup 448 -> 384) and was 14 to 16% slower on every run. Off. Register pressure is a hard limit on this GPU: a change that adds live registers to the solver loop needs to save far more than it adds.

Same-session medians, 16,384 worlds, humanoid 400 steps from the default pose: Geas 2.49-2.51M, lucidrains mujoco_warp v4 2.54-2.55M (within 2%). `geas validate` 19 checks PASS.
