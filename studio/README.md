# Training Studio with the armature-sim backend

A local web page to train microDuck policies on this computer: pick a recipe (HD-1910 or XL330,
walk and turn or stand up), run a 64-env, 5-iteration smoke test, then the real run, and watch
curves and checkpoints arrive. Pause, resume and stop work on macOS and Linux.

It is the replica's Training Studio (`third_party/microduck-replica/software/training-studio`,
Apache-2.0, by the microduck-replica authors) with `armature_studio/` patched in at start-up:
upstream files are not edited, so upstream updates merge cleanly.

## Set up once (Mac)

```sh
cd armature-sim/third_party/microduck-replica
git sparse-checkout add software/training-studio software/studio
cd ../.. && cargo build --release
```

`software/studio/web` holds the shared web libraries and the 3D duck model (CC BY-NC-SA, fetched
from the replica, not copied into this repo).

## Run

```sh
cd armature-sim/third_party/microduck-replica/software/training
.venv/bin/python ../../../../studio/run_studio.py --open
```

Opens http://127.0.0.1:8093. On a Mac only the armature-sim recipes are shown (Apple GPU). On
Linux they appear next to the upstream CUDA recipes; `ARMATURE_STUDIO_ONLY=1` shows only ours.
`ARMATURE_STUDIO_DEVICE=cpu|cuda|mps` overrides the device. Runs are kept in `studio/state/`,
checkpoints in the replica's `logs/rsl_rl/armature_<motor>_<task>/`.

## Status

- Done: training for all four recipes, live curves, checkpoints, pause/resume/stop, environment
  check. Tested end to end with `studio/tests/test_armature_backend.py` (Linux, CPU).
- Done 14 Dec: evaluation (metrics + MP4 replay, `python/studio_eval.py`), ONNX export
  (`python/export_onnx.py`, checked against PyTorch), English UI.
- Next: JarvisLabs backend.

## English interface

The page is served in English: `build_web_en.py` copies the upstream web folder to `web-en/` at
start-up and swaps each Chinese text segment using `i18n/en.json` (run phases and errors from the
service use `i18n/service_en.json`). New upstream text shows up as "untranslated segments" when
you run `python3 studio/build_web_en.py`. `ARMATURE_STUDIO_LANG=zh` keeps the original. The long
user guide (`guide.html`) is still in Chinese.
