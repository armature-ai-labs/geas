# Training on cloud GPUs (JarvisLabs)

Geas can train on a JarvisLabs GPU with your own account. You pay JarvisLabs directly from your
balance; Geas never stores the API token.

## One-time setup

1. Install JarvisLabs' CLI: `uv tool install jarvislabs` (or `pip install jarvislabs`).
2. Create an API token at https://jarvislabs.ai/settings/api-keys and give it to their CLI, one of:
   - `geas cloud login` (runs `jl setup`, which asks for the token and saves it in jl's config), or
   - the desktop app: New run, "JarvisLabs cloud GPU", paste the token, Sign in (checked with
     JarvisLabs, then saved in jl's config file, readable only by you), or
   - `export JL_API_KEY=<token>` for one shell.
3. `geas cloud status` shows the balance; `geas cloud gpus` lists GPUs with price, vCPUs and the
   estimated time and cost of a run.

## A run

```
geas train configs/hd1910-walk.toml --cloud jarvislabs [--gpu L4] [--max-hours 4] [--yes] [--keep]
```

What happens:
1. Geas shows the GPU, price per hour, estimated time and cost, the hard cap (--max-hours), and
   asks before creating anything (--yes skips the question; the app asks with its own button).
2. One container is created on your account (`geas-<run name>`), this workspace's files (tracked
   and new, about 4 MB) are uploaded, and `scripts/cloud_train.sh` runs on the box: Rust and uv,
   the microDuck replica at the commit CI pins, `cargo build`, the PyTorch env, then
   `python/train.py --device cuda`.
3. Every 30 s Geas prints progress; every minute the box's train.log comes back into the local run
   folder, so `geas runs` and the desktop app show the curve.
4. When training ends, on Ctrl-C (or Stop in the app), on an error, or after --max-hours, Geas
   downloads the run folder (checkpoints, logs) and destroys the instance. Billing stops there.
   `cloud.json` in the run folder records the GPU, instance, minutes and estimated cost.
   With --keep the instance stays up (and keeps billing): `geas cloud destroy <id>`.

If Geas itself is killed, the instance keeps running: `geas cloud status` lists Geas instances
still up, and `geas cloud destroy <id>` stops them.

## What runs where, and which GPU

On the box, our Rust env steps the robots on the CPU cores (MuJoCo C) and the PyTorch learner runs
on the GPU. The learner is small, so speed follows the vCPU count, not the GPU: L4 (28 vCPU, about
Rs 41/h) trains HD-1910 walking (3,000 iterations, 4,096 robots) in about 50 min for about Rs 36.
Measured reference: 0.80 s per iteration on a 28-vCPU JarvisLabs box (docs/six-run-benchmark.md).
Geas GPU physics needs an Apple GPU, so cloud runs use CPU physics; `--resume` is not supported
on the cloud yet.

## Spot instances and resume (17 Dec 2026)

```
geas train configs/hd1910-walk.toml --cloud jarvislabs --gpu L4 --spot
geas train --resume runs/<run>/model_1500.pt --iters 1500 --cloud jarvislabs --spot
```

- `--spot` creates a spot container: about a third cheaper (L4 Rs 27.54/h vs Rs 41.31/h; RTX PRO
  6000 Rs 109/h vs Rs 207/h on 17 Dec), but JarvisLabs can take it back. `geas cloud gpus` shows
  both prices.
- Every checkpoint the box finishes writing (model_N.pt, every 250 iterations by default) is copied
  into the local run folder within about a minute.
- If the instance disappears, is paused, or does not answer for 3 minutes, Geas destroys what is
  left of it, creates a new one (`<name>-r2`, `-r3`, ...; up to `--spot-retries`, default 3), uploads
  the newest local checkpoint and continues with the iterations still to go. The earlier log is
  kept as `train.instanceN.log`; `cloud.json` lists every instance with its minutes and the total
  cost. On-demand runs are not retried.
- `--resume model_N.pt --iters K` with `--cloud` runs K more iterations from N (as locally).
- The desktop app has an On-demand / Spot switch under the GPU list.

Speed note: the 14 Dec benchmark ran the standard mjlab pipeline (MuJoCo Warp on CUDA) on an RTX PRO
6000 at 0.98 s per iteration against 0.80 s for our Rust env on the same box's CPU cores, so Geas
keeps CPU physics on NVIDIA boxes for robots this small. A MuJoCo Warp option matters for bigger
robots and more robots per run; it is not the default.
