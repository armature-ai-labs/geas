# geas_vla: SmolVLA on MLX

`smolvla.py` is Geas's own SmolVLA inference (LeRobot `lerobot/smolvla_base` weights) on the current MLX (0.32.5).
It is checked against mlx-smolvla 0.1.2 (Apache-2.0), which pins MLX < 0.32.3, using `compare.py`.

```
python compare.py inputs OUT/inputs.npz
.venv-smolvla-ref/bin/python compare.py ref  CK OUT/inputs.npz OUT/ref.npz
.venv-mlx/bin/python         compare.py ours CK OUT/inputs.npz OUT/ours.npz [float32|bfloat16]
python compare.py diff OUT/ref.npz OUT/ours.npz
.venv-mlx/bin/python profile_stages.py CK OUT/inputs.npz [float32|bfloat16] [cameras]
```

## Result, 17 Dec 2026, M2 Max, smolvla_base, two 640x480 cameras, same inputs and noise

fp32, largest difference relative to the largest reference value, per stage:

| stage | rel. diff |
|---|---|
| vision features | 5.8e-6 |
| image tokens | 6.7e-7 |
| prefix K/V, layers 0 and 15 | under 5.4e-6 |
| first velocity | 8.3e-7 |
| final 50x6 action chunk | 2.6e-6 |

bf16 against the fp32 reference: chunk max 2.7%, mean 0.4%.

Median latency per 50-action chunk (GPU idle):

| | fp32 | bf16 |
|---|---|---|
| mlx-smolvla 0.1.2 (MLX 0.32.2) | 210 ms | 220 ms |
| geas_vla (MLX 0.32.5), 2 cameras | 179 ms | 168 ms |
| geas_vla, 1 camera | 130 ms | 121 ms |

Where the time goes (fp32, 2 cameras): vision 70 ms, decoder prefix 32 ms, preprocessing 10 ms, 10 Euler steps 61 ms.

Normalisation follows LeRobot's exact key match: smolvla_base's stats files hold only per-dataset keys
(`so100.buffer.action.mean`), so state and action are identity for the base model. Fine-tuned checkpoints
with `observation.state.*` and `action.*` keys get mean/std.
