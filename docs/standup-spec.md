# StandUp-Flat-MicroDuck: spec for the Rust port

Source: `Mjlab-StandUp-Flat-MicroDuck` in fanhao375/microduck-replica @ 034bb0c
(`software/training/src/mjlab_microduck/tasks/microduck_standup_env_cfg.py`, mjlab 1.3.0),
resolved by building the config in the replica's own env on 13 Dec 2026. Pollen's
microduck_rl @ 5cb94ac has the same task; the replica's copy is the one we follow.

The replica registers stand-up for XL330 only. The HD-1910 version is the same task with the
actuator swapped, exactly as the replica's `microduck_hd1910_env_cfg.py` does for walking
(Feetech BAM, kp_fw 5, vin 7.4 to 8.0, drop gain 0 to 0.2, vin_min 7.0, delay 3 to 6 substeps).

## What the policy learns

Get up from any of four starts and hold a stand: face down, face up, the sitting keyframe, or
already standing. After iteration 2500 it also tracks a commanded trunk height, roll and pitch
while standing. Head pose is commandable throughout (same command as walking).

## Model

- Scene `robot/microduck/scene.xml` (includes `robot_allcollisions.xml`): extra mesh collision
  geoms on the trunk (battery), hips, legs and head shells, so the duck can lie on its back,
  front and sides.
- Collision rules (mjlab `FULL_COLLISION`, applied the way mjlab applies them): named geoms
  matching `.*_collision` collide (feet condim 3, priority 1, friction 1.0; others condim 1);
  other **named** geoms are disabled; **unnamed geoms keep their XML flags**. The extra mesh
  geoms are unnamed, so they collide (contype 1, conaffinity 1, condim 3). Checked by compiling
  the mjlab entity: 11 colliding geoms in the stand-up model.
- Found while checking this: the walking model has three unnamed `self_collision_only` geoms
  (trunk, both legs; contype 2, conaffinity 2) that mjlab keeps, so legs collide with each other
  and the trunk while walking. Our walking port disabled them. Fixed in the shared loader.
- Sim: dt 5 ms, decimation 4 (50 Hz), implicitfast, pyramidal, newton 10 iterations, ls 20.
  Same as walking.

## Episode

- 6 s = 300 control ticks. Terminations: time out, NaN state. No fall termination.
- Action: joint position targets = HOME + action (scale 1), BAM actuators, 3 to 6 substep delay.

## Reset (`set_random_ground_state`, after `reset_base` x,y in +-0.5 m and joints at HOME)

Mode by probability (normalised), yaw uniform in [-pi, pi):
| Mode | Orientation | Trunk z (m) | Joints |
|---|---|---|---|
| face down | +90 deg pitch | 0.05 to 0.09 | HOME |
| face up | -90 deg pitch, then roll +-90 deg about the body long axis | 0.05 to 0.09 | HOME |
| sitting | pitch, roll uniform +-10 deg | 0.05 to 0.09 | sit keyframe + N(0, 0.12) on all 14 |
| standing | pitch, roll uniform +-10 deg | 0.11 to 0.12 | HOME |

Sit keyframe: hip_roll 0, hip_pitch -0.4079 / +0.4079, knee 1.35 / -1.35, ankle 0 (left / right);
yaw and neck/head stay at HOME. Root velocity zeroed.

Mix curriculum (iteration = 24 ticks): face down / face up / sit / stand =
0.20/0.00/0.40/0.40 from 0, 0.35/0.10/0.30/0.25 from 600, 0.30/0.25/0.25/0.20 from 1500,
0.30/0.35/0.20/0.15 from 2500.

## Observations

- Actor (61): identical layout and corruption to walking (IMU misalignment 6 deg, lag 0 to 1,
  noise, encoder bias, joint_vel lag 1), command slots [twist 3, head 4, body 6].
- Critic (74): walking critic minus foot_height: base_lin_vel, base_ang_vel, gravity, joint_pos,
  joint_vel, actions, twist, foot_air_time 2, foot_contact 2, foot_contact_forces 6, head 4, body 6.

## Commands

- twist: uniform x,y in +-0.01, yaw rate in +-0.05, resample 6 to 12 s, 20% "forward" envs get
  x = 0.3 (the base mjlab default is not overridden), no standing or heading envs. Obs only, no reward.
- head_pose: same as walking (resample 2 to 5 s, range curriculum to iteration 2000).
- body_pose: 6D [x, y, z, roll, pitch, yaw], resample 2 to 5 s, 30% exact-zero commands.
  Ranges: x,y +-0.005 m and yaw +-0.05 rad always; z and roll/pitch widen: z +-0.005 / roll,pitch
  +-0.05 from 0; z -0.010..0.005, +-8 deg from 2500; z -0.018..0.008, +-12 deg from 3000;
  z -0.04..0.03, +-15 deg from 4000.

## Rewards (each x dt = 0.02)

| Term | Weight (curriculum) | Formula |
|---|---|---|
| pose_stand_legs | 2.0 | mean over 10 leg joints of exp(-((q - home)/0.5)^2) |
| head_pose_tracking | 0.75 | mean over 4 of exp(-((q - home - cmd)/0.5)^2) |
| head_pose_bias | 0 (0.5 at 3000, 1.5 at 4000) | -mean abs(EMA_1s(err * gate)) * gate, gate = upright gate below |
| pose_stand_l1 | 1.25 | -mean over legs abs(q - home) |
| height_stand | 1.0 | exp(-((z - 0.115)/0.04)^2) |
| height_stand_sharp | 1.0 (0.5 at 3000, 0.2 at 4000) | same with std 0.015 |
| height_stand_l1 | 7.5 | -abs(z - 0.115) |
| com_upward_velocity | 0.75 | max(vz, 0) while z < 0.125 |
| gentle_rise | 0.005 | -abs(a_z), a_z = finite diff of trunk vz over 20 ms, 0 on the first tick |
| arrival_damping | 0 (-0.025 at 3000, -0.05 at 4000) | world w_x^2 + w_y^2 of trunk x gate |
| upright_linear | 1.5 | 1 - 2(qx^2 + qy^2) |
| upright_sharp | 1.5 (1.0 at 3000, 0.5 at 4000) | exp(-tilt_sq/0.09) x smoothstep((z - 0.06)/0.055) |
| standing_composite | 3.75 (2.5 at 3000, 1.5 at 4000) | exp(-((z-0.115)/0.04)^2) x exp(-tilt_sq/0.16) x exp(-mean_legs((q-home)^2)/0.16) |
| body_pose_tracking | 0 (1.5 at 2500, 3 at 3000, 4 at 4000) | mean of 3 Gaussians: z (std 0.01, target 0.115 + cmd), roll, pitch (std 5 deg) |
| action_rate_l2 | -0.1 (walking ramp to -1.0 at 1500) | sum (a - a_prev)^2 |
| joint_torque_rate_l2 | 0 (-1e-3 at 3000) | sum (tau - tau_prev)^2, prev kept across episodes |
| body_ang_vel | -0.05 | world w_x^2 + w_y^2 of trunk |
| angular_momentum | -0.02 | root subtree angular momentum squared |
| self_collisions | -1.0 | number of robot-robot contacts |
| dof_pos_limits | -1.0 | soft limit violation (factor 0.9) |

tilt_sq = 2(qx^2 + qy^2) of the root quaternion. Upright gate (arrival_damping, head_pose_bias):
smoothstep((z - 0.09)/0.02) x smoothstep((45 deg - tilt)/25 deg).

## Other curricula (same as walking)

Head command range, trunk and head CoM range, action rate. Pushes (x,y root velocity kicks every
3 to 6 s): 0 until 500, +-0.08 m/s until 1000, +-0.3 after.

## Training

rsl_rl PPO, same hyperparameters as walking, 24 steps per env, `max_iterations` 15000. Every
curriculum stage is reached by iteration 4000, so we measure where it actually converges before
committing to 15000 on the Mac.

## Results: HD-1910 on the M2 Max (13 to 14 Dec 2026)

Run `runs/su_hd1910_mps_4096_20261213_2120`: 4096 envs, 15,000 iterations, MPS learner,
~2.37 s per iteration, 35,583 s (9 h 53 min) in total. Evaluated with `python/eval_standup.py`
(curriculum frozen at its final stage: full head and body commands, pushes +-0.3 m/s), one
synchronised 6 s episode per start pose. Success = upright (z > 0.07 m, tilt < 30 deg) for the
whole last second. t_up = time to first reach z > 0.09 m and tilt < 20 deg.

| Checkpoint (training time) | Face down | Face up | Sitting | Standing |
|---|---|---|---|---|
| 2500 (~1 h 39 min) | 100%, 0.32 s | 99%, 0.53 s | 100%, 0.18 s | 100% |
| 4000 (~2 h 38 min) | 100%, 0.33 s | 99%, 0.48 s | 100%, 0.18 s | 100% |
| 6000 | 100%, 0.35 s | 100%, 0.46 s | 100%, 0.17 s | 100% |
| 10000 | 100%, 0.35 s | 100%, 0.45 s | 100%, 0.18 s | 100% |
| 14999 (final) | 100%, 0.36 s | 100%, 0.46 s | 100%, 0.18 s | 100% |
| 14999 in the replica's mjlab sim | 100%, 0.35 s | 100%, 0.46 s | 100%, 0.19 s | 100% |

(256 envs per pose in our sim, 64 in the replica's.) Final trunk height 0.116 m in both sims
(target 0.115). Tilt at the end is 6 to 8 deg from checkpoint 4000 on because the policy is
tracking commanded body roll and pitch (up to +-15 deg), which starts at iteration 2500.

Takeaways: getting up is learned by iteration 2500 (under 2 hours on the laptop); the remaining
iterations add body-pose tracking. 4000 to 6000 iterations is enough for this task; 15,000 is not
needed. Getting up from lying down in 0.3 to 0.5 s is very fast and likely a flip; watch a
replay before trusting it on hardware.

## Results: XL330 (Mac, Training Studio run 91b8f249114d, 14 Dec 2026)

6000 iterations, 4096 envs, PyTorch MPS, 4 h 24 min (~2.6 s/iter, partly contended). Evaluated in our
sim through the Studio (64 robots per start pose, 6 s episodes, final curriculum stage):

| checkpoint | face down | face up | sitting | standing |
|---|---|---|---|---|
| 2000 | 14% | 0% | 94% (0.23 s) | 100% |
| 3500 | 22% | 0% | 98% (0.24 s) | 100% |
| 5000 | 27% | 0% | 95% (0.24 s) | 100% |
| 5999 (final) | 23% (2.5 s) | 0% | 100% (0.23 s) | 100% |

Plateau, not undertraining. Replay: face down it pushes into a kneel and stays there; face up it
never rolls over (tilt stays ~64 deg). HD-1910 reached 99-100% on every pose by iteration 2500.
Likely cause: XL330 torque. Stall torque kt*V/R is ~0.65 Nm at 5 V against ~0.9-1.5 Nm for the
HD-1910, with higher internal friction (load_friction_motor 0.27 vs 0.07). Options: reward shaping
for a different get-up (roll to side, then kneel), a lighter body, or ship XL330 with sit-to-stand
and balance only. Export: Studio bundle `exports/model-5999/policy-bundle.zip`.

## Variant: `standup-roll` (roll, then kneel), for weak servos (14 Dec 2026)

Chosen by Sandeep after the XL330 plateau above. Same observations (61 / 74), resets, curriculum,
episode length and success test as `standup`; only rewards change, and only while lying. "Lying" is
a smooth gate on body-frame gravity g: 1 below cos(tilt) = 0.3, 0 above 0.7. Body-frame g is
(0, 0, -1) upright, x = +1 face down, x = -1 on the back, |y| = 1 on a side (checked on resets).

| term | while lying | why |
|---|---|---|
| roll_to_side (new, w 1.0) | max(abs(g_y), max(g_x, 0)) | on a side or face down beats the back; the old terms scored back and side the same (cos tilt = 0 for both) |
| tuck_to_kneel (new, w 2.0) | mean over legs of exp(-((q - q_sit) / 0.5)^2) | fold the knees to the sitting angles so the hips come over the feet; from sitting XL330 already stands 100% |
| pose_stand_legs, pose_stand_l1 | x 0.25 | these pull the legs straight (HOME) and made a full tuck a net loss (-0.7 vs +0.33) |
| action_rate_l2 | x 0.25 | the curriculum ramps it to -1.0; weak servos need short bursts to roll and rise |

Reward per tick with zero actions (XL330): back 2.6, face down 3.3, standing 9.7, so standing stays
far ahead and lying on a side cannot become a resting state. With every new weight at its neutral
value the code is the replica task: `standup` rewards are bit-identical to the previous build (checked,
max difference 0.0). Task names: `standup-roll` in train.py, mlx_ppo.py and the Studio recipes
`armature-<motor>-standup-roll(-mlx)`. Evaluate with the normal stand-up evaluation (same success test).

Honest caveat: face-up resets already include up to 90 deg of roll, so many start half on a side, yet
scored 0%. The roll term alone will not fix it; the bet is the tuck. If XL330 simply lacks the torque
to rise from a kneel, this will show the same plateau and the answer is hardware (a lighter body or
stronger servos) or shipping XL330 without fall recovery.

### standup-roll v1 result (Studio run a020ff782593, MLX, stopped at iteration 2116)

| checkpoint | face down | face up | sitting | standing |
|---|---|---|---|---|
| v1 1500 | 0% (tilt 75) | 0% (tilt 82) | 86% | 95% |
| plain 1500 | 16% (tilt 30) | 0% (tilt 68) | 86% | 98% |
| v1 2000 | 0% (tilt 71) | 0% (tilt 81) | 100% | 100% |
| plain 2000 | 14% | 0% | 94% | 100% |

Replay at 1500: face up it now rolls onto a side and curls the legs in (the plain run never rolled);
face down it tucks into a deep kneel. Then it rests there. Cause: level rewards (paid every tick on a
side / tucked) made resting a safe local optimum. Stopped by agreement with Sandeep.

## Variant: `standup-roll2` (progress-only shaping), started 14 Dec 22:21 (run 67978d9dbd8e)

Same as v1 except roll_to_side and tuck_to_kneel are potential differences:
w * (phi' - phi) / dt per tick (gamma 1), w = 2 each, phi_side = side * lying + (1 - lying),
phi_tuck = tuck * lying + (1 - lying). phi is 1 whenever not lying, so standing up never lowers it.
A roll from back to side pays +2 once, a full tuck up to +2; resting anywhere pays 0 from these
terms (checked: -0.04/s lying still, vs standing ~9/s total). Falling from standing loses phi, a small
extra fall penalty. A first try with gamma 0.99 charged a standing robot ~2.5/s and was dropped.
`standup` rewards remain bit-identical to the replica task.

### standup-roll2 results (Studio run 67978d9dbd8e, MLX, 6000 iterations, 3 h 46 min, 15 Dec 2026)

Success per start pose (time to upright). Our sim: Studio/eval_standup, 64 robots per pose, 6 s.

| checkpoint | sim | face down | face up | sitting | standing |
|---|---|---|---|---|---|
| 1500 | ours | 95% (0.48 s) | 98% (0.56 s) | 100% (0.21 s) | 98% |
| 2000 | ours | 98% (0.40 s) | 100% (0.51 s) | 100% (0.21 s) | 100% |
| 2000 | replica (mjlab) | 100% (0.36 s) | 100% (0.53 s) | 98% (0.21 s) | 98% |
| 6000 (final) | ours | **100% (0.31 s)** | **100% (0.48 s)** | **100% (0.21 s)** | **100%** |
| plain `standup`, 5999 | ours | 23% | 0% | 100% | 100% |

Replays: from its back it swings onto a side, gets its legs under itself and stands (~0.5 s); face
down it tucks and rises. At 2000 the sitting start pitched forward onto its front before rising; the
final policy rises straight up. Get-ups are very fast (0.3 to 0.5 s), likely harsh for real XL330
gearboxes: smoothing is the next step before hardware. Final action_rate_l2 term -0.99 per s.
Export: Studio bundle `studio/state/runs/67978d9dbd8e/exports/model-6000/` (policy.onnx, policy.json).
Conclusion: the XL330 was not torque-limited for getting up; the plain rewards never showed it the
way. Progress-only (potential) shaping is what worked; level shaping (v1) made a resting trap.

## Variant: `standup-smooth` (v2 plus a joint speed limit), 15 Dec 2026

v2 rewards plus a leg-joint speed penalty (w -0.02 per (rad/s)^2 above 5 rad/s, about half the
XL330 no-load speed, to be replaced by a bench-measured value), no action-rate discount while
lying, w_com_up 0.25 and w_gentle 0.02. MLX, resumed from v2 model_6000 for 3000 iterations
(curriculum kept at its final stage via `ae_set_common_step`), 6295 s on the M2 Max.
Run: `runs/2026-12-15_13-30_mlx_standup-smooth_xl330_4096`.

| model_9000 | Face down | Face up | Sitting | Standing |
|---|---|---|---|---|
| Our Rust sim | 100%, 0.33 s | 100%, 0.47 s | 100%, 0.23 s | 100% |
| Replica mjlab sim | 100%, 0.32 s | 100%, 0.48 s | 100%, 0.24 s | 100% |

Get-up times did not change from v2. The speed penalty fell to about -0.01 per step, so leg joints
stay under 5 rad/s: the fast get-up comes from the robot's small size, not from joints moving
faster than the servos can. Exported: `model_9000.onnx` (single file). XL330 only.
