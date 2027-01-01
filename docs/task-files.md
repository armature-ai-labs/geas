# Task files

A task says what a robot should learn: what it is asked to do, how it starts, what earns and costs reward,
and how all that changes during training. Tasks are TOML files, so a new one needs no Rust.

## Make your own

```bash
geas new slow-walk --from velocity-real     # makes projects/slow-walk with task.toml and train.toml
geas tasks show slow-walk                   # every setting, explained, with its value now
# change projects/slow-walk/task.toml
geas tasks check slow-walk                  # what is wrong with it, all at once
geas train projects/slow-walk
```

`task.toml` holds only what is different from its base:

```toml
schema = 1
name = "slow-walk"
title = "Walk slowly, without sliding"
base = "velocity-real"

[commands]
forward = [0.0, 0.2]

[rewards.foot_slip]
weight = -0.3
```

`geas tasks` lists the tasks that come with Geas and your own. The desktop app shows the same list under Train.
`geas train`, `eval` and `export` take a task by name, by project folder or by file.

## The pose it stands in

A policy's actions and joint readings count from the pose the robot stands in, so a policy only works with the
pose it was trained with. There are two:

| `start.straight_legs` | Pose | Tasks |
|---|---|---|
| `false` | Knees bent, neck 20 degrees forward (the replica's STAND2) | `velocity`, `velocity-real` |
| `true` | Every joint at zero: straight legs, level head | `velocity-straight` |

On our real duck the neck could not hold the bent-knee pose and the stand never settled; with every joint at zero
it stands balanced (Priyanka Gupta, try-microduck, software/training/docs/zero-pose-retrain.md). The pose goes with
the policy in its duck package. Robotd only takes a new pose when it starts: restart it, or the duck, after import.

## The top of the file

| Key | What it is |
|---|---|
| `schema` | Always 1 |
| `name` | Small letters, digits and dashes |
| `base` | The task this one starts from: a built-in name, or another file, relative to this one |
| `kind` | `walk` or `get-up`. Only needed without a base, and then every setting must be in the file |
| `title`, `about` | For people. `title` is what the app shows |
| `iterations` | Suggested training length |

## Settings

`geas tasks show velocity` and `geas tasks show standup` print every setting of the two kinds with its meaning
and unit. Reward names are the ones in the training log and on a run's page in the app.

- A setting that this kind of task does not use is refused, not ignored.
- A reward with an unusual sign, such as a positive weight on sliding feet, is allowed with a note.
- Times are in seconds, angles in radians unless the name ends in `_deg`.

## Settings that change during training

`[curriculum]` holds settings that start easy and get harder, as `[from this iteration, value]`:

```toml
[curriculum]
"rewards.action_rate.weight" = [[0, -0.1], [500, -0.2], [1000, -0.6]]
```

Iterations count as if 4,096 robots were training; with more robots each stage comes sooner, after the same
amount of practice.

**Setting a plain value for something the base changes during training replaces those stages.** With
`base = "velocity"`, `[rewards.action_rate] weight = -0.3` holds -0.3 from start to finish.

## What a run keeps

Every run folder gets a `task.toml` with the whole task, written out without a base. Scoring and exporting use
that copy, so a run can be repeated after its project has changed or gone.

## Built-in tasks

They are in [crates/geas-core/tasks](../crates/geas-core/tasks). When they moved out of Rust on 31 December
2026, all six gave the same observations, rewards and resets to the bit on both servo models, through every
stage, and on GPU physics for the two walking tasks. A test keeps their numbers from changing unnoticed.

## Not in a file yet

- New reward terms. A file can weigh, switch off and tune the existing ones; adding one still takes Rust.
- The control rate (50 per second), the robot model, and how loosely each joint may leave the home pose while
  walking (`posture_std` in crates/geas-core/src/task.rs).
- Tasks for robots other than the microDuck.
- A get-up task is scored on the standard get-up exam, and its commands and rewards are not part of the score.
