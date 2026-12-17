#!/usr/bin/env bash
# Armature Gym, benchmark B1 (raw physics throughput), one command:
#   ./scripts/run_b1.sh            full run (about 2 to 3 minutes)
#   ./scripts/run_b1.sh --quick    shorter run to check everything works
# Results land in results/<date>-<host>/ as b1.jsonl, machine.json and summary.md.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SECONDS_PER=5
ENVS="1,64,256,1024,4096"
LOOP_ENVS="1,64,256"
ROBOT="replica"   # replica (default, HD-1910 build we follow) or pollen
for arg in "$@"; do
  case "$arg" in
    --quick) SECONDS_PER=1; ENVS="1,64,256"; LOOP_ENVS="1,64" ;;
    --robot=*) ROBOT="${arg#--robot=}" ;;
    *) echo "usage: $0 [--quick] [--robot=replica|pollen]"; exit 2 ;;
  esac
done

# Pinned robot models.
# replica: fanhao375/microduck-replica (HD-1910 build), software/training MJCF, sparse checkout.
# pollen:  pollen-robotics/microduck_rl, newer XL330 export (convex hulls capped at 64 vertices).
REPLICA_COMMIT="034bb0c9a12cd82867e8a00a6d3684e001b37814"
MICRODUCK_RL_COMMIT="5cb94acc14fdaeca0e0e2b20e076b18761db0aaf"
MUJOCO_PY_VERSION="3.17.0"   # same MuJoCo as the Rust side (mujoco-rs 7.2.0)

need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing '$1'. $2"; exit 1; }; }
need git  "Install Xcode command line tools: xcode-select --install"
need cargo "Install Rust: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
need uv   "Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh"

# 1. Robot model
mkdir -p third_party
if [[ "$ROBOT" == "replica" ]]; then
  if [[ ! -d third_party/microduck-replica ]]; then
    echo "== Fetching microduck-replica robot model only (sparse, pinned commit)"
    git clone -q --filter=blob:none --no-checkout https://github.com/fanhao375/microduck-replica third_party/microduck-replica
    git -C third_party/microduck-replica sparse-checkout set software/training/src/mjlab_microduck/robot
  fi
  git -C third_party/microduck-replica checkout -q "$REPLICA_COMMIT"
  MODEL="$ROOT/third_party/microduck-replica/software/training/src/mjlab_microduck/robot/microduck/scene_walk.xml"
elif [[ "$ROBOT" == "pollen" ]]; then
  if [[ ! -d third_party/microduck_rl ]]; then
    echo "== Fetching microduck_rl model files (pinned commit)"
    git clone -q --filter=blob:none https://github.com/pollen-robotics/microduck_rl third_party/microduck_rl
  fi
  git -C third_party/microduck_rl checkout -q "$MICRODUCK_RL_COMMIT"
  MODEL="$ROOT/third_party/microduck_rl/src/mjlab_microduck/robot/microduck/scene_walk.xml"
else
  echo "unknown robot '$ROBOT'"; exit 2
fi

# 2. Machine info
HOST="$(hostname -s)"
OUT="results/$(date +%Y-%m-%d_%H%M)-$HOST-$ROBOT"
mkdir -p "$OUT"
if [[ "$(uname -s)" == "Darwin" ]]; then
  CHIP="$(sysctl -n machdep.cpu.brand_string)"
  PCORES="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)"
  ECORES="$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo 0)"
  NCPU="$(sysctl -n hw.logicalcpu)"
  MEM_GB="$(( $(sysctl -n hw.memsize) / 1073741824 ))"
  OS="macOS $(sw_vers -productVersion)"
  POWER="$(pmset -g batt | head -1 | sed "s/.*'\(.*\)'.*/\1/")"
else
  CHIP="$(lscpu | sed -n 's/^Model name: *//p' | head -1)"
  NCPU="$(nproc)"; PCORES="$NCPU"; ECORES=0
  MEM_GB="$(( $(grep MemTotal /proc/meminfo | awk '{print $2}') / 1048576 ))"
  OS="$(uname -sr)"; POWER="n/a"
fi
cat > "$OUT/machine.json" <<EOF
{"host": "$HOST", "chip": "$CHIP", "p_cores": $PCORES, "e_cores": $ECORES, "logical_cpus": $NCPU,
 "memory_gb": $MEM_GB, "os": "$OS", "power": "$POWER", "date": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
 "git_commit": "$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo none)",
 "robot": "$ROBOT", "model": "$MODEL",
 "replica_commit": "$REPLICA_COMMIT", "microduck_rl_commit": "$MICRODUCK_RL_COMMIT"}
EOF
echo "== $CHIP | P-cores $PCORES, E-cores $ECORES | ${MEM_GB} GB | $OS | power: $POWER"
[[ "$POWER" == "Battery Power" ]] && echo "   Note: on battery. Plug in for comparable numbers."

# 3. Rust bench
echo "== Building Rust bench (first build downloads a hash-checked MuJoCo 3.17.0)"
cargo build --release -q
THREADS="$PCORES"; [[ "$NCPU" != "$PCORES" ]] && THREADS="$PCORES,$NCPU"
echo "== Rust: envs $ENVS, threads $THREADS"
./target/release/geas-bench --model "$MODEL" --envs "$ENVS" --threads "$THREADS" \
  --seconds "$SECONDS_PER" | tee "$OUT/b1.jsonl" >/dev/null

# 4. Python baselines
echo "== Python env (mujoco $MUJOCO_PY_VERSION)"
[[ -d .venv ]] || uv venv -q .venv
uv pip install -q --python .venv/bin/python "mujoco==$MUJOCO_PY_VERSION" numpy
echo "== Python rollout (C++ thread pool), envs $ENVS"
.venv/bin/python python/bench_python.py --model "$MODEL" --mode rollout --envs "$ENVS" \
  --threads "$NCPU" --seconds "$SECONDS_PER" >> "$OUT/b1.jsonl"
echo "== Python loop (single thread), envs $LOOP_ENVS"
.venv/bin/python python/bench_python.py --model "$MODEL" --mode loop --envs "$LOOP_ENVS" \
  --seconds "$SECONDS_PER" >> "$OUT/b1.jsonl"

# 5. Summary
.venv/bin/python python/summarize.py "$OUT" | tee "$OUT/summary.md"
echo
echo "Saved: $OUT"
