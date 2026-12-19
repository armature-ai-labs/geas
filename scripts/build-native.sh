#!/bin/sh
# Builds the Rust robot models (crates/geas-vla) as the Python module geas_vla.geas_vla_native,
# which `geas serve` uses for pi0.5. Run after changing crates/geas-vla or geas-vla-py.
#   scripts/build-native.sh [--features cuda|vulkan]
set -e
cd "$(dirname "$0")/.."
PY="${PYO3_PYTHON:-$PWD/.venv-serve/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3)"
PYO3_PYTHON="$PY" cargo build -p geas-vla-py --release "$@"
case "$(uname -s)" in
  Darwin) src=target/release/libgeas_vla_native.dylib ;;
  *) src=target/release/libgeas_vla_native.so ;;
esac
cp "$src" python/geas_vla/geas_vla_native.abi3.so
echo "built python/geas_vla/geas_vla_native.abi3.so"
