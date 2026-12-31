# SO-101 arms in the Geas app

Tried on simulated arms only so far. This page says what each step does and what it cannot tell you.

## Connect

Plug in the arm's USB adapter, switch on its power, then **Add hardware > Find arms**. Geas opens only ports with a
servo adapter it knows (WCH, Silicon Labs, FTDI) and pings servos 1 to 6. Nothing moves and torque stays off.

## Calibrate

With torque off, press **Start calibrating**, move every joint by hand from end to end, press **Finish**. An arm that
is not calibrated does not move. Geas keeps the result on this computer and writes nothing to the servos; if a servo's
own offset changes later, the calibration is dropped. A joint is refused if it covered less than 70% or more than 115%
of its designed travel, or crossed the encoder's zero point.

After that the arm stays 2 degrees inside the ends you showed it and below the speed in its robot profile. It stops
where it is if a joint is blocked or a servo goes silent.

## Stop

The arm holds, then each joint gives way to its own weight, at 0.5 rad/s at most. It never pushes. Torque goes off when
nothing has moved for a second. In simulation that takes 6 to 22 seconds; 30 is the limit, 12 when the app is closing.
A second stop, or **Cut power now**, turns torque off at once and the arm drops.

If the arm loses its own power it drops. If only the USB cable comes out, Geas can no longer reach it: use the arm's
power switch.

## Measure

Real servos stick, lag and sag. A policy trained against perfect ones meets that for the first time on the robot.
Each joint swings 12 degrees to either side at 0.05, 0.1 and 0.3 rad/s. Geas fits a small model to the slowest and the
fastest sweep and scores it on the one in between, next to a perfect servo:

| Number | Meaning |
|---|---|
| Sticks | how far the goal gets ahead before the joint moves; for loaded joints, the larger of up and down |
| Lags | from sending a goal to seeing its effect in a reading, USB and app included |
| Error, perfect servo | how wrong a simulation with perfect servos is about this joint |
| Error, this model | the same with the fitted model |

A joint whose numbers should not be used says why: it did not follow, the model does not match, or its weight seems to
pull it upwards (wrong direction or calibration).

What it cannot tell you:
- Gear play and sticking look the same to the servo's own encoder, so they are one number.
- Top speed: slow sweeps never reach it. The profile's limit is used.
- Other poses: friction and sag are scaled with how far out the weight hangs, but measured in one pose.

Fits are saved with the arm in `arms.json`, and every reading in `arm-measurements/`, in the app's data folder.
`geas_robot::servo::ServoModel` simulates a joint from them. Geas has no SO-101 training task yet; it will use this model.

## Without an arm

`GEAS_SIM_ARMS=2` adds two simulated arms with motors, friction and weight. `GEAS_SIM_ARMS_MOVE=1` moves their joints
from end to end for 8 seconds in every 20 while torque is off, for trying calibration.

## Credit

The sweeps, the servo model and the moment arms follow
[so101-hybrid-manipulation](https://github.com/enesbirlik/so101-hybrid-manipulation) (Apache-2.0), which measured them
on a real SO-101.
