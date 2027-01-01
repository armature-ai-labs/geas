# geas mcp: let an AI agent operate a robot

`geas mcp` gives an AI agent robots as tools, over the [Model Context Protocol](https://modelcontextprotocol.io).
The agent can read what a robot is, move it inside its limits, see what happened, and stop it.

**Every robot here is simulated.** The server opens no serial port and no network connection, so
nothing an agent does through it can move a real machine.

## Use it

Claude Code:

```bash
claude mcp add geas -- geas mcp
```

Any other MCP client: run `geas mcp` as a stdio server. If the client starts it outside your Geas
workspace, name the workspace: `geas --root /path/to/workspace mcp`.

Then ask for something: "Walk the duck half a metre forward, then turn it left and tell me where it
ended up."

## The robots

| Robot | What is simulated |
|---|---|
| `microduck` | MuJoCo physics, the servo model and sensor noise used in training, and your trained walking policy. It can drift, lag behind the speed it was asked for, and fall |
| `so101` | Joint motion at the arm's speed limit. No gravity, contact, objects or camera |

The duck does not do exactly what it is asked, as on the floor. In one test with the 18 December walking
policy, 0.3 m/s for 5 seconds moved it 1.27 m instead of 1.5 m, and turning at 0.8 rad/s for 2 seconds
turned it 44 degrees instead of 92. The agent is told what really happened after each move.

The duck needs a workspace set up with `scripts/setup.sh` and a trained walking policy. It takes the
newest walking checkpoint that was packed for a duck (without any, the newest under `runs/`), or the one you give with `--policy`. Without them the arm
still works, and `list_robots` says why the duck does not.

Your own robots from the workspace's `robots/` folder ([robot-profiles.md](robot-profiles.md)) appear
too. One that takes joint targets gets the same joint simulation as the SO-101.

## The tools

| Tool | What it does |
|---|---|
| `list_robots` | Each robot, what its simulation covers, and whether it is ready |
| `describe_robot` | The robot's guide, limits, commands and safety rules |
| `robot_state` | Joint positions now and, for the duck, position, heading, speed and tilt |
| `send_commands` | Walking speeds for up to 10 seconds, head pose, beak |
| `move_joints` | Joint targets for an arm |
| `stop` | Stop one robot or all of them |
| `reset_simulation` | Back to the start, clearing a stop or a fall |

## How it keeps a robot inside its limits

- **Refused, not trimmed.** One value outside the robot's profile refuses the whole request, and the
  agent is told every problem. The checks are in `crates/geas-robot/src/limits.rs`.
- **A second check on every step.** Arm joints cannot pass their limits or the speed limit even if a
  bad target got through.
- **Moves end by themselves.** The robot's own thread ends a walk when its time is up, whether or not
  the agent is still there. No move is longer than 10 seconds, so the agent has to look again.
- **A stop gets through.** Every call runs on its own thread, so a stop acts while a move is running.
  It then latches: every move is refused until the simulation is reset.
- **Leaving stops it.** Cancelling a call or closing the connection ends the move.

An agent can call `reset_simulation` itself. It is told to do so only when the person asks, but
nothing enforces that. That is acceptable in a simulation. A real robot will need a reset that only a
person can do.

## Protocol

Protocol version 2026-07-28 and the `initialize` versions back to 2024-11-05. Tested with the official
Python client: `uv run --no-project --with mcp python tests/mcp_client.py`.

Claude Code connects and lists the seven tools. A full conversation with an agent has not been tested yet.
