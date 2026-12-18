# Training on several Macs

`geas train` can use the GPUs of several Apple-silicon Macs for one run. Each Mac simulates its own
robots on its own GPU (`--envs` per Mac) and computes the learning update on its own data; only the
policy update crosses the network, never the simulation. MLX's ring backend (TCP, any network)
carries it; `mlx.launch` starts one trainer per Mac over SSH.

```bash
geas cluster check --hosts mymac.local,friendsmac.local      # SSH, same commit, link speed
geas train configs/hd1910-walk-gpu.toml --hosts mymac.local,friendsmac.local --sync exact
geas train configs/hd1910-walk-gpu.toml --procs 2             # two trainers on this Mac (a test)
```

## Sync modes

| Mode | What crosses the network | Per iteration | Use it on |
|---|---|---|---|
| `exact` (default) | gradients after every minibatch, plus the KL and a finite flag: one all-reduce of ~1.8 MB, 20 times | ~40 ms on a Thunderbolt cable or 10 GbE, ~300 ms on 1 GbE | a cable or 10 GbE |
| `light` | weights and Adam state once, after each Mac's own update | a few ms on a cable, ~40-60 ms on Wi-Fi | Wi-Fi, 1 GbE |

An iteration is about 850 ms on an M2 Max (4,096 robots), so `exact` costs about 5% on a fast link.
`exact` is the same as training one big batch on one machine (every Mac takes the same step).
`light` lets each Mac step on its own data and then averages, which is slightly less exact; use it
where `exact` would spend more time on the network than on training. `geas cluster check` measures
the link and suggests one.

Both modes keep the Macs' weights identical: every Mac starts from the same seed, the observation
normalisers and the advantage scaling use statistics over all Macs, and a checksum of the weights
is compared every 50 iterations (the run stops if they ever differ). Each Mac gets its own robot
and action-noise seeds. Only the first host writes logs and checkpoints.

## Requirements

- Apple-silicon Macs (Geas GPU physics needs the Apple GPU). A faster and a slower Mac run at the
  slower one's pace; give the faster Mac more robots later (per-host `--envs` is not wired yet).
- The workspace at the **same path** on every Mac, on the same commit, set up with
  `scripts/setup.sh`.
- SSH from the first Mac to the others without a password prompt (`ssh-copy-id`), and the Macs kept
  awake (System Settings, or `caffeinate`).
- Thunderbolt: connect the Macs with a Thunderbolt cable and use their Thunderbolt Bridge addresses
  as hosts (IP over Thunderbolt, roughly 1-2.5 GB/s on Thunderbolt 4).

## What it does not use (yet)

Apple's RDMA over Thunderbolt 5 (macOS 26.2+, MLX's JACCL backend) moves data machine to machine
with microsecond latency. It needs Thunderbolt 5 on every Mac (M4 Pro / Max and later); the M2 Max
has Thunderbolt 4. A 1.8 MB policy does not need it; large models (VLA fine-tuning) will.

## Checked (18 Dec 2026)

On one M2 Max with two trainers (`--procs 2`): both modes ran with bit-identical weights every
iteration; `geas cluster check --procs 2` measured 0.19 ms latency and 1.1 ms per 1.8 MB all-reduce
over localhost (a loopback figure, not a network one). Not yet run across two Macs.

How much faster a walking policy trains with two Macs depends on how well PPO uses the bigger batch:
expect about 1.5-1.8x, to be measured (a 8,192-robot run on one Mac predicts it).

Sources: Apple WWDC26 session 233 and technote TN3205 (RDMA over Thunderbolt, JACCL); MLX distributed
guide (ring, JACCL backends); arXiv 2609.18066 (measured Thunderbolt 5 RDMA and 10 GbE all-reduce).
