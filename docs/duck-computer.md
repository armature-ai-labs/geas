# Checking a duck's own computer

In the Geas app: a duck's page, **Computer** tab. It answers one question: can the small computer inside
the duck keep up with its 50 steps a second?

## How to run one

1. Turn the duck on and put it on the same network as this computer.
2. Put it on its stand and have a policy running. Standing still under a policy counts.
3. Press **Check for 10 minutes**. The one-minute look is for a first impression: heat needs longer.

## What it reads

Geas opens the same data stream that the duck's Studio sends to any open page, and keeps about one reading
a second. It sends page heartbeats and no commands. While it is connected, the duck does the same work as
with its Studio open in a browser.

| Number | Where it comes from |
|---|---|
| Steps a second | the control program's own rate over its last window |
| Late steps | its count of steps that took longer than their 20 ms |
| Heat | the hottest sensor on the board |
| Slowed down | the kernel's thermal limit on the processor clock |
| Policy running | the duck's state is "policy" or "walking" |

Studio asks the control program for these every 2 seconds.

## Verdicts

| Verdict | When |
|---|---|
| Fast enough | none of the below, over 5 minutes or more, with a policy running for 30 s or more |
| Keeps up so far | the same, but in a shorter check |
| Keeps up, but no policy was running | none of the below, but it was not tested under load |
| Something to watch | a dip under 95% of the rate, more than 0.1% late steps, 80 °C or more, a restart, or readings missing for over 10% of the time |
| Does not keep up | the average rate is under 95%, more than 1% late steps, or the processor was slowed down by heat |

These limits are our own starting points. No duck in the field has been used to set them yet.

## What it cannot tell you yet

- How long reading sensors, running the policy and moving the servos each take. The control program does
  not report it; that needs a small addition there.
- Memory use, for the same reason.
- Anything on a duck whose Studio has a password: Geas does not sign in to ducks.

Stopping a check early keeps what it read. Quitting Geas during one does not.

The last result for each duck is kept on this computer, in the app's data folder under `duck-checks/`.
