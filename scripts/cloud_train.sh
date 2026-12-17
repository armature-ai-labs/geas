#!/usr/bin/env bash
# Runs on a cloud Linux box with an NVIDIA GPU (started by `geas train --cloud jarvislabs`):
# installs Rust and uv if missing, fetches the pinned microDuck replica, builds the Geas env, sets
# up the PyTorch env and trains with python/train.py on CUDA (physics on the box's CPU cores).
#   scripts/cloud_train.sh RUN_DIR -- <python/train.py arguments>
# Writes RUN_DIR/STATUS: running, then "done" or "failed <step>".
set -uo pipefail
RUN="$1"; shift
[ "${1:-}" = "--" ] && shift
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$RUN"
echo running > "$RUN/STATUS"
fail() { echo "failed $1" > "$RUN/STATUS"; echo "== geas cloud: failed at $1"; exit 1; }
step() { echo "== geas cloud: $*"; }
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

step "box: $(nproc) vCPU, $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
step "installing tools"
command -v cargo >/dev/null || { curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q; } || fail rust
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh -s -- -q; } || fail uv
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

# Robot models and servo parameters: the microDuck replica at the commit CI pins.
R="$ROOT/third_party/microduck-replica"
step "robot models"
bash "$ROOT/scripts/fetch_replica.sh" || fail replica

step "building the Geas env (cargo build --release)"
cd "$ROOT" && cargo build --release -q -p geas-core || fail build

step "setting up the PyTorch env (uv sync)"
cd "$R/software/training" && uv sync --frozen --python 3.12 -q || fail python-env

step "training"
uv run --frozen python "$ROOT/python/train.py" "$@" --device cuda --log-dir "$RUN"
code=$?
if [ $code = 0 ]; then echo done > "$RUN/STATUS"; else echo "failed train $code" > "$RUN/STATUS"; fi
exit $code
