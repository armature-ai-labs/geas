"""End-to-end check of the armature backend through the real StudioService (no HTTP):
environment ready, smoke run (64 envs, 5 iterations) completes, checkpoints are found,
then a short train run is paused (SIGSTOP), resumed and stopped.

  ARMATURE_STUDIO_DEVICE=cpu .venv/bin/python ../../../../studio/tests/test_armature_backend.py

ARMATURE_TEST_RECIPE picks the recipe (default armature-hd1910-standup); for example
armature-hd1910-velocity-mlx tests the MLX learner (needs armature-sim/.venv-mlx).
"""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import armature_studio  # noqa: E402

armature_studio.install(force=True)
from training_studio.service import StudioService  # noqa: E402


def wait(svc, run_id, statuses, timeout):
    t = time.time()
    while time.time() - t < timeout:
        run = svc.get_run(run_id)
        if run["status"] in statuses:
            return run
        time.sleep(1)
    raise TimeoutError(f"{run_id} still {svc.get_run(run_id)['status']}")


RECIPE = os.environ.get("ARMATURE_TEST_RECIPE", "armature-hd1910-standup")


def main():
    state = Path(tempfile.mkdtemp(prefix="studio-test-"))
    svc = StudioService(state, armature_studio.TRAINING_ROOT)
    env = svc.environment()
    for c in env["checks"]:
        print(("OK  " if c["ok"] else "FAIL") + f" {c['name']}: {c['detail']}")
    assert env["ready"], "environment not ready"
    recipes = [r["id"] for r in svc.state()["recipes"]]
    print("recipes:", recipes)
    assert RECIPE in recipes
    run = svc.create_run({"recipe_id": RECIPE, "kind": "smoke"})
    run = wait(svc, run["id"], {"completed", "failed"}, 900)
    print("smoke:", run["status"], run["phase"], "metrics", len(run["metrics"]), "checkpoints", [c["name"] for c in run["checkpoints"]])
    assert run["status"] == "completed" and run["checkpoints"], run["logs"][-15:]
    train = svc.create_run({"recipe_id": RECIPE, "kind": "train",
                            "config": {"num_envs": 64, "iterations": 200, "save_interval": 5}})
    wait(svc, train["id"], {"running"}, 300)
    t = time.time()
    while not svc.get_run(train["id"])["metrics"] and time.time() - t < 300:
        time.sleep(1)
    paused = svc.pause(train["id"])
    it = paused["progress"]["iteration"]
    time.sleep(5)
    assert svc.get_run(train["id"])["progress"]["iteration"] == it, "iterations advanced while paused"
    print("paused at iteration", it)
    svc.resume(train["id"], {})
    time.sleep(8)
    print("after resume iteration", svc.get_run(train["id"])["progress"]["iteration"])
    stopped = svc.stop(train["id"])
    print("stop:", stopped["status"], "checkpoints", len(stopped["checkpoints"]))
    assert stopped["status"] == "stopped"
    smoke = svc.get_run(run["id"])
    cp = smoke["checkpoints"][-1]["id"]
    ops = ["export"] + (["evaluate"] if os.environ.get("ARMATURE_TEST_EVAL") == "1" else [])
    for kind in ops:
        svc.operate(smoke["id"], kind, {"checkpoint_id": cp})
        t = time.time()
        while svc.get_run(smoke["id"])["operation"]["status"] == "running" and time.time() - t < 900:
            time.sleep(1)
        r = svc.get_run(smoke["id"])
        c = next(x for x in r["checkpoints"] if x["id"] == cp)
        print(kind, r["operation"]["status"], r["operation"].get("error"), c.get("export_url") or c.get("video_url"))
        assert r["operation"]["status"] == "completed", r["logs"][-10:]
        if kind == "evaluate":
            print("summary:", {k: c["evaluation_summary"].get(k) for k in ("kind", "trials", "successes", "replay")})
    svc.shutdown()
    print("PASS")


if __name__ == "__main__":
    main()
