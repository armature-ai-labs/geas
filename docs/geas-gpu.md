# Geas GPU physics: what it supports, switches and settings

`crates/geas-gpu` generates Metal kernels for one MuJoCo model and steps many copies of it on an
Apple GPU, one SIMD group (32 lanes) per world. The default step is two kernels per substep: a front
kernel (kinematics, mass matrix, passive and actuator forces, collisions, constraint rows) and a
solver kernel (Newton solver, integration). Every supported feature is checked against MuJoCo C
3.17 by `geas validate`. Measurements behind every default are in
[gpu-physics-phase1.md](gpu-physics-phase1.md).

## Supported

- Bodies: one free joint on a root body, hinge joints; up to 32 dofs per world.
- Dof damping, hinge stiffness, armature; per-world damping, armature and dof friction loss.
- Actuators on hinge joints: fixed gain, affine bias (motors and position servos), control and force
  limits; one actuator per dof.
- Gravity.
- Collisions: plane vs convex mesh (MuJoCo's hull hill climb), plane vs sphere, capsule and box,
  sphere vs sphere and capsule, capsule vs capsule, between the world and bodies or two moving bodies.
  Bounding-sphere culling, contact margin, per-world sliding friction for pairs where the mesh geom
  decides.
- Convex mesh vs convex mesh (self collisions), as MuJoCo 3.17's default nativeccd: GJK, EPA and
  multi-contact by polygon clipping (up to 4 contacts per pair), zero margin and gap. Runs in its
  own kernel (`geas_mm`, one thread per world) before the front kernel, from one C/Metal source
  (`ccd_mesh.h`). On in the env stepper; `GEAS_GPU_SELFCOLL=0` turns it off. Checked by `mm_check`
  (fp32 vs MuJoCo's fp64: about 0.5% of colliding pairs get a different contact count on near-ties,
  mean depth difference 3e-7 m) and, in double precision on the CPU, by `ccheck/ccd_check.c`
  (identical contact counts). Costs about 8% of the GPU job at 16,384 robots.
- Constraints: dof friction loss, joint limits, contacts with condim 1 or 3, pyramidal friction cone,
  solref/solimp impedance and reference acceleration.
- Solver: Newton (MuJoCo's mj_solPrimal: exact line search, Huber friction, Cholesky / tree L'DL
  Hessian with rank-one updates).
- Integrators: Euler (with or without eulerdamp) and implicitfast.

## Not supported yet (the model loader returns an error naming the feature)

- Ball and slide joints; more than one free joint; more than 32 dofs.
- Other pair types (box vs box, cylinders, mesh vs primitive, height fields; listed as
  `unsupported` pairs). Mesh-mesh pairs with a margin or gap, or with nativeccd / multiccd turned off.
- Explicit `<contact><pair>` and `<exclude>` entries; condim 4 or 6; elliptic cones.
- Tendons, equality constraints, fluid forces, gravity compensation.
- Actuators: activation dynamics, non-fixed gains, non-joint transmissions, more than one per dof.
- CG and PGS solvers; RK4 and implicit (full) integrators.

## Kernel switches (preprocessor defines in `msl_fused.metal.txt`)

On by default:

| Switch | What it does |
|---|---|
| `F_MJW` (host sets it) | MuJoCo Warp's solver start: warmstart acceleration as is, no M-only certificate. `--mjc-start` / `GEAS_MJW=0` uses MuJoCo C's start. |
| `F_TGROWS` | Solver kernel keeps jaref, jv and force in threadgroup memory. |
| `F_TGSQ` (host picks) | Squeezed solver-kernel layout for robots that would leave the 4 KB bracket. |
| `F_HUPD`, `F_HUPD_MAX 8` | Rank-one Hessian factor updates when up to 8 rows change state. |
| `F_DIET` | The workspace carries only what the solver reads. |
| `FX_DEVROWS`, `KIN_ONEWAVE` | Row arrays in device memory for the front kernel; one-wave subtree coms and composite inertias. |
| `F_AUX` (env stepper sets it) | Export qfrc_bias, qfrc_actuator and constraint force without dof friction for the servo model. |
| `F_EXP` (env stepper sets it) | Export the reward sensors (foot sites, body angular velocity, subtree angular momentum, contact groups). |
| `BDR_N` (env stepper sets it) | Per-world inertial-frame position, mass and principal inertia for the randomised bodies (`GpuStepper::build_with`, `body_params`). `GEAS_GPU_BDR=0` leaves the GPU on the model's values (test only). |

Per-robot choice (off by default):

| Switch | Effect when on |
|---|---|
| `F_JV_CONTACT` (`GEAS_JV_CONTACT=1`) | J x one lane per contact: humanoid +3 to +7%, microDuck -5%. |

Measured and kept off (code kept for reference):

| Switch | Result |
|---|---|
| `F_SPATIAL_H` | Spatial Hessian for world contacts: humanoid 400-step +2 to +13%, lying -5 to -9%, duck neutral. |
| `F_LS3` | Three line-search points per row pass: -14 to -16% (register pressure). |
| `F_LS_REG` | Line-search rows in registers: duck -10%. |
| `F_MULM_BAL` | Balanced M x across lanes: duck -3%, humanoid lying +2%. |
| `F_DQ_PRE`, `F_HIDX` | Per-contact D prepass, precomputed Hessian index: 3 to 7% slower. |
| `F_BV_CSR` | Flat chain lists for body velocities: 1 to 5% slower. |

## Environment variables

| Variable | Meaning |
|---|---|
| `GEAS_MJW=0` | MuJoCo C's solver start. |
| `GEAS_FB_LAYOUT=0/1/2` | Force the solver-kernel layout (device rows / plain / squeezed). |
| `GEAS_JV_CONTACT=1` | Per-contact J x. |
| `GEAS_TEAM`, `GEAS_FA_TEAM` | Lanes per world (32, 16 or 8) for the solver / front kernel. 32 is fastest. |
| `GEAS_CMAX` | Contact capacity per world (default: sum of the pairs' maximum, capped). |
| `GEAS_CAPTURE`, `GEAS_CAPTURE_AT` | Write a GPU trace for Xcode (needs `METAL_CAPTURE_ENABLED=1`). |
| `GEAS_BENCH_MIN`, `GEAS_BENCH_REPS`, `GEAS_SPEED_START` | `full_check` benchmark settings. |
