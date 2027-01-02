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

Say that you hold the duck, then press a command or its key: U stand up, B balance 2 s, W walk 2 s, S back, A and D turn,
R drive. Space stops and keeps standing. Each command ends by itself. Walk goes at 0.1 m/s. Esc is Stop all.

## What stops the duck by itself

`apps/geas/service/src/duck_guard.py` has the limits, in one place at the top. It watches 50 times a second.

| | Ends gently: eases to standing, motors stay on | Motors off at once |
|---|---|---|
| Lean | 20° balancing, 15° walking | 35° |
| Hips | twist 22° balancing (36° with the first zero-pose walk), 33° walking; swing 20° and 28° in half a second | |
| Heat | a servo at 45 °C, the beak at 60 °C; motors off 10 s later | 55 °C, the beak 70 °C |
| Servo readings | | none or the same for a quarter of a second |
| Battery | under 7.0 V while moving | |
| Time | the time of the command, 20 s at most | |
| Geas or the Wi-Fi gone | while balancing or walking | |

It does not let a move start under 7.4 V (standing) or 7.7 V (balancing, walking), with a servo within 3 °C of its limit,
with more than 2% of servo readings lost, leaning more than 20°, or with folded legs. It never undoes an E-STOP, never
starts a move, and only looks at a duck that somebody else stood up. Recordings of the last 50 moves are in `~/duck-logs`.

## Battery and power

Nothing on the duck measures its charge. The servos report voltage in steps of 0.1 V, and every percentage is a guess from
that: the control program and the Studio already disagree by 15 points at the same voltage. So the limits above are in volts.
Each servo also reports its motor current; what the whole battery gives, and what the duck's computer takes, is not measured.
