#!/usr/bin/env bash
# Armature Gym benchmark B2: the full HD-1910 velocity task env in Rust.
#   ./scripts/run_b2.sh [--quick]
# Step 1 checks the Rust BAM actuator against reference cases from the genuine Python BAM (B4-a).
# Step 2 runs the full env (physics + BAM every substep + obs + rewards + resets + DR).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SECONDS_PER=5; ENVS="64,256,1024,4096"
[[ "${1:-}" == "--quick" ]] && { SECONDS_PER=1; ENVS="64,256"; }

REPLICA_COMMIT="034bb0c9a12cd82867e8a00a6d3684e001b37814"
if [[ ! -d third_party/microduck-replica ]]; then
  mkdir -p third_party
  git clone -q --filter=blob:none --no-checkout https://github.com/fanhao375/microduck-replica third_party/microduck-replica
  git -C third_party/microduck-replica sparse-checkout set software/training/src/mjlab_microduck/robot
fi
git -C third_party/microduck-replica checkout -q "$REPLICA_COMMIT"
RB="$ROOT/third_party/microduck-replica/software/training/src/mjlab_microduck/robot"
MODEL="$RB/microduck/scene_walk.xml"; PARAMS="$RB/hd1910/1910_m6.json"

if [[ "$(uname -s)" == "Darwin" ]]; then
  PCORES="$(sysctl -n hw.perflevel0.physicalcpu)"; NCPU="$(sysctl -n hw.logicalcpu)"; CHIP="$(sysctl -n machdep.cpu.brand_string)"
else
  NCPU="$(nproc)"; PCORES="$NCPU"; CHIP="$(uname -m)"
fi
THREADS="$PCORES"; [[ "$NCPU" != "$PCORES" ]] && THREADS="$PCORES,$NCPU"
OUT="results/$(date +%Y-%m-%d_%H%M)-$(hostname -s)-b2"; mkdir -p "$OUT"

echo "== Building"
cargo build --release -q
echo "== B4-a: Rust BAM M6 vs genuine Python BAM (2000 cases per motor)"
./target/release/bam_check "$PARAMS" tests/data/bam_ref_hd1910.json | tee "$OUT/bam_check.txt"
./target/release/bam_check params/xl330_m6.json tests/data/bam_ref_xl330.json | tee -a "$OUT/bam_check.txt"
echo "== B2: full env, $CHIP, envs $ENVS, threads $THREADS"
for M in hd1910 xl330; do
  P="$PARAMS"; [[ "$M" == "xl330" ]] && P="params/xl330_m6.json"
  ./target/release/b2 --model "$MODEL" --params "$P" --motor "$M" --envs "$ENVS" --threads "$THREADS" \
    --seconds "$SECONDS_PER" --label "rust-env-b2-$M" >> "$OUT/b2.jsonl"
done
echo "Saved: $OUT"
