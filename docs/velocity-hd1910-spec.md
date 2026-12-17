# Velocity-Flat-MicroDuck-HD1910: what the Rust env implements

Source of truth: `fanhao375/microduck-replica` @ 034bb0c, `software/training`, task
`Mjlab-Velocity-Flat-MicroDuck-HD1910` (mjlab 1.3.0, BAM @ 62bd8ce). Resolved by building the
replica's own config on 13 Dec 2026 and printing every term.

## Simulation
- dt 5 ms, decimation 4 (50 Hz policy), episode 20 s (1000 ticks)
- implicitfast, pyramidal cone, Newton, 10 iterations / 20 line-search, tolerance 1e-8
- Collisions (FULL_COLLISION): robot `*_collision` geoms only; feet condim 3, priority 1, friction 1.0; others condim 1

## Actuator: BAM M6, HD-1910 (`robot/hd1910/1910_m6.json`, LuwuDynamics, Apache 2.0)
- Position servos replaced by torque motors, forcerange +-(8.0 V * kt / R) = +-1.016 Nm
- Every substep: Feetech goal limiter (max_velocity * dt), P controller (kp_fw 5, error gain 0.166,
  max PWM 0.97), DC motor with back-EMF, supply voltage per env U(7.4, 8.0) minus drop gain
  U(0, 0.2) * sum|tau_prev|, floor 7.0 V
- Friction budget (m6) written into dof_frictionloss, viscous into dof_damping, stiff friction solref
  (-5e4, -2e2) / solimp (0.99, 0.9999, 0.001, 0.5, 2)
- External load = -qfrc_bias + qfrc_constraint - own DOF-friction constraint force (from efc rows)
- Command delay 3 to 6 substeps, resampled every substep
- **Validated:** `bam_check` vs genuine Python BAM, 2000 random cases, max error 7e-16 Nm torque,
  2e-16 Nm friction (PASS)

## Observations (actor, 61)
base_ang_vel 3 (IMU misalignment up to 6 deg, noise +-0.03, lag 0-1 tick resampled every 64),
projected_gravity 3 (same misalignment, noise +-0.01, lag 0-1), joint_pos_rel 14 (+ encoder bias
+-0.015, noise +-0.001), joint_vel 14 (lag 1 tick, noise +-0.25), last_action 14, twist 3,
head_pose 4, body_pose 6.

## Rewards (weight, x dt 0.02)
track_linear_velocity 2.0 (std sqrt 0.1), track_angular_velocity 2.0 (std sqrt 0.5), upright 2.0
(std sqrt 0.05), variable_posture 1.0 (legs), body_ang_vel -0.05, angular_momentum -0.02,
joint_pos_limits -1.0 (soft factor 0.9), action_rate_l2 -0.1, feet_air_time 3.0 (0.125 to 0.3 s),
feet_clearance -2.0 (0.02 m), feet_swing_height -0.25, feet_slip -0.1, self_collision -1.0,
head_pose_tracking 2.0 (std 0.5). body_pose_tracking and head_pose_bias have weight 0 (skipped).

## Terminations
time_out 20 s, bad_orientation > 70 deg, NaN state. (out_of_terrain_bounds never fires on flat ground.)

## Commands
twist U(-0.4,0.4) x U(-0.3,0.3) x U(-1,1), resample 3 to 8 s; 20% forward-only (vx >= 0.3),
15% turn in place, 2% standing. head_pose 4 and body_pose 6 ranges, resample 2 to 5 s.

## Randomisation
Startup: supply voltage and drop gain, encoder bias, IMU misalignment, foot friction U(0.7,1.3) shared
by both feet, trunk mass+inertia (pseudo-inertia alpha range). Reset: trunk CoM +-3 mm, head bodies
CoM +-3 mm, BAM friction scale U(0.9,1.1), armature scale U(0.9,1.1) per joint, base pose
(z 0.12 to 0.13, yaw), joints to HOME. Interval: velocity push +-0.3 m/s every 3 to 6 s.
Note: the config also lists a "base_com" startup event (+-2.5 cm) whose body list is empty; it has
no effect in mjlab, so it is off here too.

## Parity check (random actions U(-0.2, 0.2), 64 envs)
| | replica (mjlab, Warp CPU) | Rust env |
|---|---:|---:|
| reward per step | 0.1058 | 0.1060 |
| mean episode length (ticks) | 69.3 | 66.8 |
| track_linear_velocity | 1.062 | 0.995 |
| track_angular_velocity | 0.495 | 0.515 |
| upright | 1.054 | 1.083 |
| pose | 0.919 | 0.926 |
| body_ang_vel | -0.163 | -0.156 |
| action_rate_l2 | -0.0369 | -0.0370 |
| foot_clearance | -0.00098 | -0.00104 |
| foot_swing_height | -0.0186 | -0.0054 |
| foot_slip | -0.00029 | -0.00027 |
| head_pose_tracking | 1.979 | 1.979 |
(Per-term values are per tick before the dt factor.) Different engines (MuJoCo Warp float32 vs
MuJoCo C float64) and different random streams, so exact equality is not expected.

## Not yet ported / known gaps
- Critic observation (76 dims: + base_lin_vel, foot height, air time, contact, contact forces)
- Curriculum (action-rate weight, standing envs, pose ranges, CoM ranges)
- Contact sensor runs per tick, mjlab per substep: foot_swing_height and air_time see fewer landings
- Heading-controlled commands (rel_heading_envs = 0 in this task, so unused)
- Rough terrain variant
