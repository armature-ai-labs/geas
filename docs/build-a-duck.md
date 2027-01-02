# Build a duck

In the Geas app: **Add or build**, then **Build a duck**. It takes a microDuck with Feetech HD-1910 servos from a box of
parts to the check before its first walk. Progress is kept on your computer (`duck-build.json` in the app's data folder).

**Nobody has built a duck from these screens alone yet.** Steps marked "Not in the original manual" were worked out from
the CAD and the wiring diagrams.

## Two batteries, two wirings

The guide asks you to look at your battery before it shows any wiring, and then shows only the wiring that belongs to it.

| | NP-F550 | 2 x 18650 pack |
|---|---|---|
| Looks like | a flat video camera battery, no wires | two round cells with two thick wires |
| Power goes | contact board, fuse, switch board, hub | rocker switch, fuse, XT30, HAT, hub |
| The head gets power | through the servo chain (servo 33 to the HAT's J14) | from the XT30. Servo 33's free end stays unplugged |
| Comes from | the original build, with our fuse and switch board, not tried on a duck yet | Armature's own duck |

The 18650 part is not finished: how the pack is held in the trunk, and what to do with a pack that already ends in an XT30
plug, are still to be written. The app says so.

Don't mix them. If you change the battery in the guide, its wiring steps open again.

## What the app will not let you skip

These rules are in `apps/geas/service/src/guide.rs`, with tests.

- No wiring step counts as done before the battery check.
- Nothing after the power test counts as done until the meter shows no short and the right voltage. With the 18650 wiring
  there is a second test, 5 V at the HAT, before the hub is connected.
- If a later answer shows a short, the test and everything wired after it is open again.

Geas believes the numbers you type. It cannot see your meter.

## Before the first walk

Geas opens the same data stream that the duck's Studio sends to any open page, reads it once and closes it. It sends page
heartbeats and no commands. It shows whether the control program runs, how many of the 15 servos answer, the balance
sensor and the battery. What the duck does not report is shown as unknown, never as fine.

You check the rest by eye: stall protection, which way the neck leans, and the balance sensor's error. Then Geas opens
the duck's own Studio, where the walk starts. Geas does not ship a walk for a real duck.

## Whose work this is

The parts, the sizes and the order of the steps come from the build manual, CAD and videos by 机械行者Robo (Mechanical
Walker Robo) for [microduck-replica](https://github.com/fanhao375/microduck-replica-cad). Those are CC BY-NC-SA 4.0: free
to learn from, not for commercial use. Geas links to them and does not include them. The words and the sketch in Geas are
our own. Microduck is a robot by [Pollen Robotics](https://pollen-robotics.com/microduck/); Geas is not affiliated with
any of them.

## Changing the guide

Everything is in `apps/geas/service/guides/microduck.json`. `by_battery` holds what differs for one battery. `cargo test` in
`apps/geas/service` checks that the steps use exactly the screws, bearings and servos on the parts list, and that the two
wirings are not mixed.
