# A duck's electronics in 3D

Open a duck in Geas, then **Electronics**. It works without a duck; connected, it also shows live numbers.

| To | Do this |
|---|---|
| understand a part | click it: what it does, how it fails, what to check, its pins, and what it is wired to |
| follow a wire | press one under the drawing, such as Battery power; on the HAT its copper lights up too |
| look inside | pull the "Take apart" slider; "Other side" turns a board over |
| fix something | pick the fault under "Something does not work" and go through its checks in order |
| monitor | Volts, Heat and Work colour the 15 servos; below, the volts lost on the way to the head |
| find a part | type its printed name, such as U9, or a word |

## How exact it is

| Drawn | From | Exact? |
|---|---|---|
| HAT (elec_RPI_Robot_HAT, D1) | Pollen Robotics' KiCad project, Apache-2.0 | every part, pad, track and hole, to 0.01 mm; the parts' shapes are simple |
| IMU board V1.0A, wire hub V1.0A | measured on the microduck-replica project's boards | places to 0.1 mm; no copper |
| Radxa ZERO 3W, camera, distance sensor | photos | places to about 1 mm |
| Servos, battery, cables in the duck | placed by eye | only to follow the wiring |

The order of the five head servos on their cable is a guess from their voltages on one duck.

## Battery power and the HAT

**The green screw terminals on the HAT are for the speaker (J1) and microphones (J2, J9). Never connect the battery there: it
destroys the amplifier or the sound chip.** Battery power comes in at a servo plug: J13 or J14, pin 1 ground, pin 2 plus,
pin 3 signal. The HAT makes 5 V for the Radxa from it.

Servos number these pins the other way round, so a cable from a servo to the HAT has to swap its outer two wires. After such a
splice the colours may not mean what they usually do: check with a meter before you plug it in.

## Changing it

The facts are in `apps/geas/ui/boards/duck.json`: boards, texts, cables, wires, faults. `hat.json` is written by
`apps/geas/scripts/hat_board.py` from the KiCad project. After a change run `node apps/geas/scripts/check_boards.mjs`.
