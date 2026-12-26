# Robot profiles

A robot profile tells people, programs and AI agents what a robot is, what it may be asked to do and
where its limits are. It is a folder with two files:

- **`robot.toml`**: the facts. Joints, limits, commands, sensors, what a stop does, safety rules.
- **`ROBOT.md`**: the guide. How to behave as this robot's operator, in plain words.

The split (a small parts file next to a plain-language guide) comes from
[autonomous-ai/physical-ai](https://github.com/autonomous-ai/physical-ai). Geas adds joint limits,
command ranges and safety to the parts file.

```bash
geas robots                       # list the robots Geas knows
geas robots show so101            # exactly what an AI agent is told
geas robots show so101 --json     # the same facts for a program
geas robots check robots/my-arm   # check a profile you wrote
```

`show` prints `ROBOT.md` followed by the limits, written out from `robot.toml`. Keep numbers out of
`ROBOT.md`: it reads better, and they cannot drift apart.

## What a profile does not do

**A profile describes limits. Something has to enforce them.** `geas mcp` does, for simulated robots
([geas-mcp.md](geas-mcp.md)), with the checks in `crates/geas-robot/src/limits.rs`. No driver for a real
robot uses them yet. Nothing here replaces a hardware emergency stop.

## Built-in robots

| Id | Robot | An agent may send |
|---|---|---|
| `microduck` | microDuck, with HD-1910 or XL330 servos | Walking and turning speed, head pose, beak |
| `so101` | SO-101 arm | Joint targets |

They live in [`crates/geas-robot/robots/`](../crates/geas-robot/robots). `cargo test -p geas-core`
checks the microDuck's numbers against the simulator: joint order, limits, home pose, command ranges,
fall angle and control rate.

Two places where the microDuck profile is tighter than the simulator, on purpose:

- **Ankles and head roll.** Real ducks allow 70 and 20 degrees; the MuJoCo model has 90 and 25.
- **Neck pitch command.** The policies trained on offsets up to 1.1 rad above home, but the joint has
  only 0.698 rad there, so the command stops at 0.69.

The SO-101 limits are the design's, from TheRobotStudio's "new calibration" URDF. That file's
velocity and effort limits are placeholders, so the profile uses SO101-Studio's teleop speed limit
instead (60 ticks per 30 Hz cycle, 158 degrees per second).

## Add your own robot

Put a folder in your workspace's `robots/`, named after the robot's id:

```
robots/my-arm/robot.toml
robots/my-arm/ROBOT.md
```

Copy the closest built-in robot and edit it, then run `geas robots check robots/my-arm`. It then shows
up in `geas robots`. A folder with a built-in robot's id replaces the built-in one, for a robot you
have modified.

## `robot.toml`

Angles are radians and speeds rad/s or m/s. Unknown fields are errors, so a typo cannot silently drop
a limit.

| Field | Meaning |
|---|---|
| `schema` | `1` |
| `id`, `name`, `about` | `id` is lowercase letters, digits, `-` and `_`, and names the folder |
| `kind` | `arm`, `biped`, `quadruped`, `humanoid`, `mobile` or `other` |
| `sources` | Where the numbers come from. Required |
| `default_variant` | One of the `[[variant]]` ids |
| `[connect]` | `over` = `usb`, `network` or `can`; optional `port`, `baud` |
| `[control]` | `accepts` = `commands` (a policy drives the joints) or `joints`; `hz` |
| `[safety]` | `stop`: what physically happens on a stop. `rules`: what the operator must do. Optional `max_tilt`, `max_joint_speed` |
| `[[variant]]` | `id`, `name`, `servo`, optional `trained_volts = [low, high]` |
| `[[sensor]]` | `id`, `about`, `optional = true` when not every robot has it |
| `[[command]]` | `id`, `about`, `unit`, `min`, `max`. With `joint`, it is an offset from that joint's home. `expires`: seconds after which the robot drops the command unless it is sent again |
| `[[joint]]` | `name`, `group`, `min`, `max`, `home`, optional servo `id` |

Loading a profile checks that every range runs from low to high, that home is inside each joint's
limits, that a head or arm command cannot reach past its joint, that ids are not repeated, and that
`ROBOT.md` is not empty. It reports every problem at once.

In Rust: `geas_robot::built_in()`, `geas_robot::all(dir)`, `Robot::load(folder)` and `Robot::brief()`.
