# Drive a duck

A duck's Control page in Geas stands it up, balances it and walks it. It has not been tried on a real duck yet: so far it
has run against the duck's real Studio with a simulated control program.

## Once: a key for the duck's computer

The automatic stop runs on the duck, and Geas brings it there over ssh with a key. Run this once in a terminal and type the
duck's ssh password there. Geas never asks for it.

```
ssh-copy-id radxa@duck-xxxx.local
```

## Starting position

With the motors off, the page shows where the legs are, measured from the standing pose of the walk in use.

| Shown | Legs | What to do |
|---|---|---|
| Sitting | a joint is more than 75° away | straighten them by hand |
| Neutral | in between | hold the duck in the air and press Stand up: the legs straighten over two seconds |
| Standing | 10° away or less on average | press Stand up |

The duck's control program decides once, when it starts, whether the duck is sitting. Switched on with folded legs, it goes
on thinking so, even after you straighten them, and then Stand up could start an old sit-to-stand move. Geas reads this
from its log, refuses to stand the duck up, and restarts the control program when the legs have
been close to straight (15° away on average) for two seconds.

## Commands

Tick "My hands are ready to catch the duck" once; it holds until you close Geas. Then press a command or its key: U stand
up, B balance, W walk 2 s, E walk 10 s, S back, A and D turn, L legs straight, arrow keys to drive. Space stops walking.
Walk goes at 0.1 m/s. Esc is Stop all.

**The walk keeps the duck up, straight legs do not.** After Stand up the duck only holds its legs straight: put its feet on
the ground and press Balance before you let go. After a few steps it goes on balancing, for as long as you like. "Legs
straight" switches the walk off, so hold the duck first. Balancing works with its feet on the ground only: in the air it
kicks its legs.

## What stops the duck by itself

`apps/geas/service/src/duck_guard.py` has the limits, in one place at the top. It watches 50 times a second.

| What it does | When |
|---|---|
| Motors off at once | a lean over 30° while it balances; lying down (over 60° for half a second); a servo at 65 °C, the beak at 70 °C; servo readings gone or the same for half a second |
| Asks for hands, motors off 15 s later | a servo at 55 °C, the beak at 60 °C; a servo that pushes with 90% or more for 3 s; a battery under 6.9 V for 5 s |
| Walk off, legs straight | the hips go to and fro by more than 25° within half a second |
| Only says so | a servo at 45 °C; a battery under 7.7 V |

A jam or a low battery that passes within the 15 seconds ends the countdown; heat does not. When Geas or the Wi-Fi goes, the
steps stop, the duck goes on balancing, and the guard goes on watching.

It does not let a move start under 7.2 V (standing) or 7.4 V (balancing), with a servo less than 3 °C under its limit, with
more than 5% of servo readings lost, leaning more than 25°, or with folded legs. It never undoes an E-STOP and never starts
a move. Recordings of the last 50 moves are in `~/duck-logs`.

### Why these limits

From 1,200 simulated runs with the zero-pose walk v2, pushed from random sides (MuJoCo, with the measured servo
model). Not measured on a real duck yet.

- Undisturbed, the lean stays under 4°. Of the ducks that passed 20° about 1 in 20 came back; of those past 30°, none. From
  20° to lying takes a fifth of a second.
- Once it falls, nothing the servos do makes the landing softer: switched off, stiff or still walking, it hits the floor with 65
  to 68 N, and folding its legs gives 80 N. Still walking costs the motors 30 times the heat. So they go off, and the floor
  has to be soft: a mat of 2 to 3 cm.
- Hips of ducks that stayed up twisted by up to 32° and swung by up to 53°, so a limit there only interrupts. To and
  fro within half a second they stayed under 22° on the floor, and reached 33 to 43° in the air.
- Switching the walk off and easing to straight legs, which Geas did before, tips a duck that stands on its own feet in about a second.

### A soft sit-down

Not there yet. A slow scripted move from standing to sitting fell over in the simulation with every pose tried, because nothing
balances the duck on the way down. It needs a learned skill, such as the sit-down that bent-leg ducks have.

### The servos' own limit

Each HD-1910 switches itself off at 80 °C; that is the factory setting, and its cut-offs for overload and current are off. Set the heat
limit to 70 °C, as the last backup behind Geas's 55 and 65 °C. Not lower: a servo that cuts off alone leaves one joint limp
while the others push. Motors off and the duck held, from the Mac:

```
ssh radxa@duck-xxxx.local python3 - --set 70 < scripts/duck_servo_heat.py
```

Without `--set 70` it only reads. It is saved in the servos, so do it again after replacing one.

## Battery and power

Nothing on the duck measures its charge. The servos report voltage in steps of 0.1 V, and every percentage is a guess from
that: the control program and the Studio already disagree by 15 points at the same voltage. So the limits above are in volts.
Each servo also reports its motor current; what the whole battery gives, and what the duck's computer takes, is not measured.
