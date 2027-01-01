# Running a Geas policy on the Armature Duck 2.0

The Armature Duck 2.0 is a microDuck with Feetech HD-1910 servos and a Radxa Zero 3W running
Armature Studio v2 ([firmware](https://github.com/armature-ai-labs/Armature-Duck-2.0-Firmware)).
Its control program, robotd, comes from Microduck-kissqy (`firmware/duck-control`).

## Build a package

```bash
geas export runs/<run>/model_3000.pt --duck --name "Geas walk HD-1910"
# -> runs/<run>/model_3000-velocity-duck.zip
```

The zip holds `policy.onnx` (one file, weights inside), `manifest.json`,
`deployment-contract.json`, `deployment-runtime.json` and `model-info.json`.
`python/duck_package.py` writes a generic `hd1910-v1` contract:

| Field | Value | Matches |
|---|---|---|
| observation | 61 floats: gyro, gravity, joint pos - home, joint vel, last action, twist 3, head 4, body 6 | robotd `obs.rs` single layout |
| action | 14 joint targets = home + 1.0 x output, no EMA, normaliser in the ONNX | geas-core velocity and stand-up tasks |
| joints, home | robotd order; the standing pose of the policy's task (replica HOME, or all zero with `start.straight_legs`) | `TaskCfg::home` |
| BAM file, firmware P | `1910_m6.json` (sha256 ef2d51ad...), kp_fw 5 | geas-core `BamCfg` for HD-1910 |
| task, slot | `Mjlab-Velocity-Flat-MicroDuck-HD1910` -> walk, `Mjlab-StandUp-Flat-MicroDuck-HD1910` -> stand | robotd `task_slot` |
| command limits | contract: task config ranges; runtime file: last curriculum stage | robotd `clamp_command` |

Checks before the zip is written: every check of the duck Studio importer
(`studio/model_package.py`), an onnxruntime shape test (`obs[1,61] -> actions[1,14]`), and, when
`GEAS_DUCK_VALIDATOR` points at it, robotd's own contract parser:

```bash
git clone https://github.com/kissqy/Microduck-kissqy && cd Microduck-kissqy/microduck-hd1910/firmware
# add duck-control/examples/geas_validate.rs calling duck_control::deployment::Contract::load(path)
RUSTUP_TOOLCHAIN=stable cargo build --release -p duck-control --example geas_validate
export GEAS_DUCK_VALIDATOR=$PWD/target/release/examples/geas_validate
```

The duck runs `robotd validate-policy` again on import, so its installed version has the final say.

## Import and first run

1. Duck on a stand or held, torque off, no walking policy active.
2. Studio (`http://<your-duck>.local:8000/`), More -> Models -> Import, pick the zip, assign the walk slot.
   If its standing pose differs from the last walk model's (see [task-files.md](task-files.md)), restart robotd or the duck.
3. Tuning & Feel: set walk **action scale 1.0, head lowpass 1.0, legs lowpass 1.0**. Geas policies
   are trained without target filters; robotd's defaults (0.5 and 0.7) are for the official alpha
   policies and would put a filter the policy never saw between it and the servos.
4. Torque on, stand, zero command. Then small forward commands (0.1 m/s) in a harness.
5. Record video and the Studio log; compare with the sim metrics (falls, speed vs command, yaw error).

The first Geas package: `runs/mlx_bench_hd1910_velocity/model_3000-velocity-duck.zip`
(MLX, 3000 iterations; replica sim 0 falls, 66% of commanded forward speed; onnx sha256 be33328f...).
Accepted by the duck Studio importer and robotd's contract parser on 15 Dec 2026; not yet run on hardware.

## Walking seeds, 16 Dec 2026

Three seeds of configs/hd1910-walk.toml (seed 1, 2, 3; 3000 iterations each, about 1.5 h per seed
with MLX on the M2 Max), compared with the earlier run (seed 42, runs/mlx_bench_hd1910_velocity) in
our sim with 1,024 robots x 60 s (1,024 robot-minutes):

| Policy | Falls per robot-minute | Velocity error (m/s) | Yaw-rate error (rad/s) | Forward speed vs command |
|---|---|---|---|---|
| seed 3 | 0.012 | 0.165 | 0.273 | 0.76 |
| seed 1 | 0.030 | 0.165 | 0.277 | 0.78 |
| seed 42 (earlier) | 0.037 | 0.170 | 0.279 | 0.72 |
| seed 2 | 0.056 | 0.170 | 0.280 | 0.75 |

Replica (mjlab) sim, 64 robots x 10 s: seed 3 had no falls and the best forward ratio (0.72).
Chosen: seed 3. Package runs/2026-12-16_walk_seed3_hd1910_4096/model_3000-velocity-duck.zip
("Armature walk seed3 (2026-12-16)", zip sha256 6fdef21e...), accepted by the Studio importer
checks and robotd's contract parser. Import it into the walk slot as in steps 2-4 above; not yet
run on hardware.

## Bring-up kit for the first hardware test, 17 Dec 2026

Folder `~/Downloads/Armature Lab/duck-bringup-2026-12-17/` (outside the repo): seed 3 walk (main),
seed 1 walk (backup, exported 16 Dec, onnx sha256 8c2437ab...), the HD-1910 get-up, SHA256SUMS.
All three pass the Studio v2.2 importer (same checks as v2.1, translated) and robotd's contract
parser (Microduck-kissqy b0aaaa5, duck-control 0.15.1).

Found in robotd while preparing it:

- The `stand` slot is robotd's standing network: with a model there, any command below the
  standing threshold runs it instead of the walk network, at `standing_gain_ratio` 0.8 of the servo
  gain. Keep it empty for walking tests; the get-up policy goes there only for a get-up test.
- Our `hd1910-v1` contract is not a "current target-filter" contract, so robotd uses the global
  Tuning & Feel values: set walk action scale 1.0 and head/legs lowpass 1.0 by hand.
- `voltage_adapt` (on by default) multiplies the action scale by 7.4 V / battery voltage (0.88 at
  8.4 V). Our policies are trained at scale 1.0 with the supply voltage randomised in the servo
  model; turn it off (`[policy] voltage_adapt = false`) for Geas policies.
- `limp_fall` is off by default: after a fall the policy keeps driving until E-Stop.
