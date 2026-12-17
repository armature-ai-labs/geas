#!/usr/bin/env bash
# B3: train the HD-1910 walking policy on this Mac. Rust env + rsl_rl PPO (replica settings).
#   ./scripts/train_b3.sh [--envs 4096] [--iters 3000] [--device mps|cpu] [--log-dir DIR]
# Needs the replica's training env (torch, rsl_rl 5.0.1): set up once with
#   cd third_party/microduck-replica && git sparse-checkout set software/training && cd software/training && uv sync --frozen --python 3.12
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" && cargo build --release -q
cd "$ROOT/third_party/microduck-replica/software/training"
exec uv run --frozen python "$ROOT/python/train.py" "$@"
