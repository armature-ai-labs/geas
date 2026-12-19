#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One-time setup of a Geas workspace: an unpacked release bundle (geas-<version>-<platform>.tar.gz)
# or a clone of the repo.
#   scripts/setup.sh            robot models, geas (built if the bundle has no binary), MLX env on
#                               macOS, PyTorch env for eval/export (about 2 GB), then geas doctor
#   scripts/setup.sh --no-torch skip the PyTorch env (training on the Mac still works)
#   scripts/setup.sh --serve    also the geas serve env (MLX + LeRobot's protocol classes)
# Needs git and uv (https://docs.astral.sh/uv/); cargo only when building from source.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TORCH=1; SERVE=0
for a in "$@"; do
  case "$a" in
    --no-torch) TORCH=0 ;;
    --serve) SERVE=1 ;;
    -h|--help) sed -n 3,9p "$0"; exit 0 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done
say() { printf '\n== %s\n' "$*"; }
need() { command -v "$1" >/dev/null || { echo "setup: $1 is needed. $2"; exit 1; }; }
need git "Install the Xcode command line tools (xcode-select --install) or your distro's git."
need uv "Install it: curl -LsSf https://astral.sh/uv/install.sh | sh   (then open a new shell)"

if [ "$(uname)" = Darwin ]; then
  # Unsigned binaries in a downloaded bundle carry the quarantine flag; clear it for this folder.
  xattr -dr com.apple.quarantine "$ROOT" 2>/dev/null || true
fi

say "robot models"
bash scripts/fetch_replica.sh

say "geas"
if [ -x target/release/geas ]; then
  echo "using the prebuilt target/release/geas ($(target/release/geas --version))"
else
  need cargo "Install Rust: https://rustup.rs (this bundle has no prebuilt geas for this platform)"
  cargo build --release --workspace
fi

if [ "$(uname)" = Darwin ]; then
  say "MLX environment (.venv-mlx)"
  [ -x .venv-mlx/bin/python ] || uv venv -q .venv-mlx --python 3.12
  uv pip install -q --python .venv-mlx/bin/python mlx numpy
fi

if [ "$TORCH" = 1 ]; then
  say "PyTorch environment for eval and export (replica's uv.lock, about 2 GB)"
  (cd third_party/microduck-replica/software/training && uv sync --frozen --python 3.12 -q)
fi

if [ "$SERVE" = 1 ]; then
  say "geas serve environment (.venv-serve)"
  [ -x .venv-serve/bin/python ] || uv venv -q .venv-serve --python 3.12
  uv pip install -q --python .venv-serve/bin/python "lerobot[async]==0.6.1" "mlx==0.32.5" tokenizers huggingface_hub safetensors
  # pi0.5 runs in Rust (crates/geas-vla); build its Python module when there is a source checkout.
  if [ -d crates/geas-vla-py ] && command -v cargo >/dev/null; then
    say "pi0.5 module (Rust on ggml)"
    PYO3_PYTHON="$PWD/.venv-serve/bin/python" scripts/build-native.sh
  fi
fi

say "geas doctor"
target/release/geas doctor || true
echo
echo "Done. Try: target/release/geas validate, then target/release/geas train configs/hd1910-walk.toml"
