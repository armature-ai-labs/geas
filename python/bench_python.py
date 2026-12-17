"""Armature Gym, benchmark B1, Python baselines.

Same workload as the Rust bench (crates/armature-bench): N envs of the robot, stand pose
plus random noise as the "policy", `decimation` physics steps per control tick, reset on
fall or timeout. Two Python styles:

  loop     a Python for-loop over envs calling mj_step (how most SB3 / gym setups work)
  rollout  mujoco.rollout with a persistent C++ thread pool, Python only between ticks
           (the fastest you can get while keeping Python in the loop)

Prints one JSON line per config on stdout and a summary table on stderr.
"""

import argparse
import json
import os
import sys
import time

import mujoco
import numpy as np
from mujoco import rollout


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--mode", choices=["loop", "rollout"], default="rollout")
    p.add_argument("--envs", default="1,64,256,1024,4096")
    p.add_argument("--threads", type=int, default=0, help="rollout threads, 0 = all cores")
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--decimation", type=int, default=4)
    p.add_argument("--timestep", type=float, default=0.005)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--ls-iterations", type=int, default=20)
    p.add_argument("--keyframe", default="STAND")
    p.add_argument("--noise", type=float, default=0.3)
    p.add_argument("--fall-height", type=float, default=0.05)
    p.add_argument("--max-ticks", type=int, default=1000)
    return p.parse_args()


def main():
    a = parse()
    m = mujoco.MjModel.from_xml_path(a.model)
    m.opt.timestep = a.timestep
    m.opt.iterations = a.iterations
    m.opt.ls_iterations = a.ls_iterations
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, a.keyframe)
    key = max(key, 0)

    d0 = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d0, key)
    stand_ctrl = d0.ctrl.copy()
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    nstate = mujoco.mj_stateSize(m, spec)
    init_state = np.empty(nstate)
    mujoco.mj_getState(m, d0, init_state, spec)
    qz = 1 + 2  # index of base height in the full-physics state: [time, qpos...]

    nthreads = a.threads or os.cpu_count()
    label = f"mujoco-cpu-python-{a.mode}"
    print(f"{label}  mujoco {mujoco.__version__}  model {a.model}", file=sys.stderr)
    print(f"{'envs':>7} {'threads':>7} {'physics st/s':>15} {'env st/s(ctl)':>15} {'ms/tick':>10} {'resets':>9}",
          file=sys.stderr)

    for n in [int(x) for x in a.envs.split(",")]:
        rng = np.random.default_rng(0)
        ticks_alive = np.zeros(n, dtype=np.int64)
        resets = 0

        if a.mode == "loop":
            datas = []
            for _ in range(n):
                d = mujoco.MjData(m)
                mujoco.mj_resetDataKeyframe(m, d, key)
                datas.append(d)
            threads_used = 1

            def tick():
                nonlocal resets
                noise = rng.uniform(-a.noise, a.noise, size=(n, m.nu))
                for i, d in enumerate(datas):
                    d.ctrl[:] = stand_ctrl + noise[i]
                    for _ in range(a.decimation):
                        mujoco.mj_step(m, d)
                    ticks_alive[i] += 1
                    z = d.qpos[2]
                    if z < a.fall_height or ticks_alive[i] >= a.max_ticks or not np.isfinite(z):
                        mujoco.mj_resetDataKeyframe(m, d, key)
                        ticks_alive[i] = 0
                        resets += 1
        else:
            threads_used = nthreads
            datas = [mujoco.MjData(m) for _ in range(nthreads)]
            states = np.tile(init_state, (n, 1))
            out = np.empty((n, a.decimation, nstate))
            runner = rollout.Rollout(nthread=nthreads)

            def tick():
                nonlocal resets, states
                ctrl = stand_ctrl + rng.uniform(-a.noise, a.noise, size=(n, 1, m.nu))
                ctrl = np.repeat(ctrl, a.decimation, axis=1)
                runner.rollout(m, datas, states, ctrl, nstep=a.decimation, state=out)
                states = out[:, -1, :].copy()
                ticks_alive[:] += 1
                z = states[:, qz]
                done = (z < a.fall_height) | (ticks_alive >= a.max_ticks) | ~np.isfinite(z)
                if done.any():
                    states[done] = init_state
                    ticks_alive[done] = 0
                    resets += int(done.sum())

        warm = time.perf_counter()
        while time.perf_counter() - warm < 0.5:
            tick()
        resets = 0
        ticks = 0
        start = time.perf_counter()
        while time.perf_counter() - start < a.seconds:
            tick()
            ticks += 1
        secs = time.perf_counter() - start
        env_steps = ticks * n
        phys = env_steps * a.decimation
        print(f"{n:>7} {threads_used:>7} {phys / secs:>15.0f} {env_steps / secs:>15.0f} "
              f"{1000 * secs / max(ticks, 1):>10.3f} {resets:>9}", file=sys.stderr)
        print(json.dumps({
            "bench": "B1", "backend": label, "mujoco": mujoco.__version__, "model": a.model,
            "envs": n, "threads": threads_used, "seconds": secs, "timestep": a.timestep,
            "decimation": a.decimation, "iterations": a.iterations, "ls_iterations": a.ls_iterations,
            "physics_steps_per_s": phys / secs, "env_steps_per_s": env_steps / secs,
            "ms_per_tick": 1000 * secs / max(ticks, 1), "resets": resets,
        }), flush=True)
        if a.mode == "rollout":
            runner.close() if hasattr(runner, "close") else None


if __name__ == "__main__":
    main()
