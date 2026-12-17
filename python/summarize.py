"""Turn a results folder (b1.jsonl + machine.json) into a markdown summary."""

import json
import sys
from pathlib import Path


def main():
    out = Path(sys.argv[1])
    machine = json.loads((out / "machine.json").read_text())
    rows = [json.loads(l) for l in (out / "b1.jsonl").read_text().splitlines() if l.strip()]

    print(f"# B1 raw physics, {machine['chip']}")
    print()
    print(f"{machine['p_cores']} P-cores, {machine['e_cores']} E-cores, {machine['memory_gb']} GB, "
          f"{machine['os']}, power: {machine['power']}, {machine['date']}")
    print()
    robot = machine.get("robot", "pollen")
    print(f"Workload: {robot} scene_walk.xml, dt 5 ms, 4 substeps per 50 Hz tick, "
          "random actions around the stand pose, reset on fall.")
    print()
    print("| Backend | Envs | Threads | Env steps/s (50 Hz ticks) | Physics steps/s | ms per tick |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in sorted(rows, key=lambda r: (r["backend"], r["threads"], r["envs"])):
        print(f"| {r['backend']} | {r['envs']} | {r['threads']} | {r['env_steps_per_s']:,.0f} | "
              f"{r['physics_steps_per_s']:,.0f} | {r['ms_per_tick']:.2f} |")
    print()
    best = {}
    for r in rows:
        b = r["backend"]
        if b not in best or r["env_steps_per_s"] > best[b]["env_steps_per_s"]:
            best[b] = r
    print("Best per backend:")
    print()
    for b, r in sorted(best.items(), key=lambda kv: -kv[1]["env_steps_per_s"]):
        per_m = 1e6 / r["env_steps_per_s"] / 60
        print(f"- {b}: {r['env_steps_per_s']:,.0f} env steps/s at {r['envs']} envs, "
              f"{r['threads']} threads (about {per_m:.1f} min per 1M env steps, physics only)")


if __name__ == "__main__":
    main()
