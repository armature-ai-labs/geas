#!/bin/zsh
# Three HD-1910 walking seeds, run one after another. Starts at START (HH:MM, default 20:00).
# Usage: nohup scripts/night_walk_seeds.sh [HH:MM] > /tmp/night_walk_seeds.log 2>&1 &
cd "${0:A:h}/.."
START="${1:-20:00}"
now=$(date +%s)
target=$(date -j -f "%Y-%m-%d %H:%M" "$(date +%Y-%m-%d) $START" +%s)
if (( target > now )); then
  echo "$(date) waiting until $START"
  sleep $(( target - now ))
fi
for s in 1 2 3; do
  out="runs/$(date +%Y-%m-%d)_walk_seed${s}_hd1910_4096"
  echo "$(date) seed $s -> $out"
  caffeinate -is ./target/release/geas train configs/hd1910-walk.toml --seed $s --out "$out"
  echo "$(date) seed $s exit $?"
done
echo "$(date) all seeds done"
