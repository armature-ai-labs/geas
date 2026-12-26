"""Armature backends for the microduck-replica Training Studio.

The replica's Training Studio (software/training-studio, Apache-2.0) launches mjlab's `train`
command and only runs on Linux with an NVIDIA GPU. This package adds a second backend without
editing the upstream files, so upstream updates still merge cleanly:

* recipes that train with armature-sim (Rust env + rsl_rl) for HD-1910 and XL330, walking and
  stand-up;
* a train command builder for those recipes (python/train.py, Apple GPU on a Mac, CUDA or CPU
  elsewhere);
* a macOS environment check (Apple GPU, the built Rust library, the replica's robot files);
* pause / resume / stop on macOS (SIGSTOP/SIGCONT on the process group; Python 3.12 on macOS has
  no os.waitid, so the stop is confirmed with `ps`);
* evaluation (python/studio_eval.py: metrics in our sim, optional replica sim, MP4 replay) and ONNX
  export (python/export_onnx.py, checked against PyTorch) for the armature recipes.

Call `install()` before creating the StudioService. JarvisLabs and an English interface come next.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import types
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # armature-sim
TRAIN_PY = ROOT / "python" / "train.py"
MLX_PY = ROOT / "python" / "mlx_ppo.py"
MLX_PYTHON = ROOT / ".venv-mlx" / "bin" / "python"
EVAL_PY = ROOT / "python" / "studio_eval.py"
EXPORT_PY = ROOT / "python" / "export_onnx.py"
REPLICA_SOFTWARE = ROOT / "third_party" / "microduck-replica" / "software"
STUDIO_DIR = REPLICA_SOFTWARE / "training-studio"
TRAINING_ROOT = REPLICA_SOFTWARE / "training"
BACKEND = "armature"

TASKS = {
    "velocity": {"name": "Velocity", "title": "walk and turn", "iterations": 3000, "category": "Walking",
                 "tags": ["flat ground", "velocity commands", "turning"],
                 "instructions": ["Starts standing; learns to follow forward, sideways and turning commands.",
                                  "Robots usually survive whole episodes within a few hundred iterations.",
                                  "Judge the gait with an evaluation, not the training curve."]},
    "velocity-real": {"name": "VelocityReal", "title": "walk and turn, inside the real duck's limits", "iterations": 3000,
                      "category": "Walking", "tags": ["flat ground", "velocity commands", "turning", "real limits"],
                      "instructions": ["Like walk and turn, with joint targets held inside the real duck's limits and",
                                       "a sharper reward for reaching slow and sideways speeds.",
                                       "Judge it with python/command_response.py, not the training curve."]},
    "standup": {"name": "StandUp", "title": "stand up after a fall", "iterations": 15000, "category": "Recovery",
                "tags": ["get up", "face down", "face up", "sitting"],
                "instructions": ["Starts face down, face up, sitting or standing; learns to get up and hold a stand.",
                                 "Every curriculum stage is reached by iteration 4000.",
                                 "Later stages also track a commanded body height and tilt."]},
    "standup-roll": {"name": "StandUpRoll", "title": "stand up after a fall (roll, then kneel)", "iterations": 6000,
                     "category": "Recovery", "tags": ["get up", "roll to side", "kneel", "weak servos"],
                     "instructions": ["Same task as stand up, plus shaping for weak servos such as XL330: while lying,",
                                      "being on a side or face down beats lying on the back, and folding the legs toward",
                                      "the sitting pose is rewarded; jerk and standing-pose penalties are reduced while lying."]},
    "standup-roll2": {"name": "StandUpRoll2", "title": "stand up after a fall (roll, then kneel, progress rewards)",
                      "iterations": 6000, "category": "Recovery", "tags": ["get up", "roll to side", "kneel", "weak servos"],
                      "instructions": ["Like roll, then kneel, but the roll and tuck bonuses pay only for progress",
                                       "(a one-off +2 for rolling from back to side, up to +2 for tucking), so resting",
                                       "on a side or in a kneel earns nothing; standing up is the only way to keep scoring."]},
    "standup-smooth": {"name": "StandUpSmooth", "title": "stand up after a fall (smooth, for real gears)",
                       "iterations": 3000, "category": "Recovery", "tags": ["get up", "smooth", "speed limit", "weak servos"],
                       "instructions": ["Like the progress-rewards get-up, plus a leg-joint speed limit (5 rad/s), no",
                                        "jerk discount while lying and a weaker push to rise fast. Best resumed from a",
                                        "trained get-up policy. Target: a 1.5 to 3 s get-up that real gears can follow."]},
}
MOTORS = {
    "hd1910": {"name": "HD1910", "title": "HD-1910", "hardware": "Feetech HD-1910 servos (Armature Duck 2.0, replica)"},
    "xl330": {"name": "XL330", "title": "XL330", "hardware": "Dynamixel XL330 servos (Pollen's original microDuck)"},
}


LEARNERS = {
    "torch": {"suffix": "", "label": "armature-sim",
              "how": "rsl_rl PPO in PyTorch: Apple GPU (MPS) on a Mac, CUDA or CPU elsewhere"},
    "mlx": {"suffix": "-mlx", "label": "armature-sim, MLX",
            "how": "the MLX port of rsl_rl PPO on the Apple GPU (Metal); checkpoints are also written in rsl_rl format"},
}


def mlx_enabled() -> bool:
    return sys.platform == "darwin" or os.environ.get("ARMATURE_STUDIO_MLX") == "1"


def armature_recipes(defaults: dict) -> list[dict]:
    recipes = []
    learners = ["torch", "mlx"] if mlx_enabled() else ["torch"]
    for task, t in TASKS.items():
        for motor, m in MOTORS.items():
          for learner in learners:
            lr_ = LEARNERS[learner]
            recipes.append({
                "id": f"armature-{motor}-{task}{lr_['suffix']}",
                "title": f"{m['title']} {t['title']} ({lr_['label']})",
                "description": f"Train the {t['title']} policy for {m['title']} on this computer with the armature-sim "
                               f"Rust simulator and {lr_['how']}.",
                "catalog": {"category": t["category"], "tags": t["tags"] + [m["title"]] + (["MLX"] if learner == "mlx" else []),
                            "preview_kind": "text",
                            "source_label": "Armature", "verification_state": "pipeline",
                            "verification_label": "Matches the replica task (parity checked)",
                            "instructions": t["instructions"]},
                "task_id": f"Armature-{t['name']}-Flat-MicroDuck-{m['name']}",
                "experiment_name": f"armature_{motor}_{task}" + ("_mlx" if learner == "mlx" else ""),
                "defaults": dict(defaults, num_envs=4096, iterations=t["iterations"], save_interval=250),
                "hardware": f"Apple Silicon Mac (Apple GPU) or any machine with the armature-sim Rust library; {m['hardware']}",
                "validation": "Same task, rewards and observations as the replica (checked side by side). Evaluate "
                              "checkpoints before using them on a robot.",
                "backend": BACKEND, "armature": {"task": task, "motor": motor, "learner": learner},
            })
    return recipes


def default_device() -> str:
    forced = os.environ.get("ARMATURE_STUDIO_DEVICE")
    if forced:
        return forced
    if sys.platform == "darwin":
        return "mps"
    return "cuda" if shutil.which("nvidia-smi") else "cpu"


def library_path() -> Path:
    ext = "dylib" if sys.platform == "darwin" else "so"
    rel = ROOT / "target" / "release"
    new, old = rel / f"libgeas_core.{ext}", rel / f"libarmature_env.{ext}"
    return new if new.exists() or not old.exists() else old


def build_armature_argv(run: dict, recipe: dict, training_root: Path, checkpoint=None, *, config: dict) -> list[str]:
    log_root = (Path(training_root) / "logs" / "rsl_rl" / recipe["experiment_name"]).resolve()
    log_dir = log_root / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_studio_{run['id']}"
    a = recipe["armature"]
    if a.get("learner") == "mlx":
        argv = [str(MLX_PYTHON), str(MLX_PY), "--task", a["task"], "--motor", a["motor"],
                "--envs", str(config["num_envs"]), "--iters", str(config["iterations"]),
                "--save-interval", str(config["save_interval"]), "--seed", str(config["seed"]),
                "--lr", str(config["learning_rate"]), "--log-dir", str(log_dir), "--torch-checkpoints"]
        if default_device() == "cpu":
            argv += ["--device", "cpu"]
        if checkpoint is not None:
            checkpoint = Path(checkpoint).resolve()
            if checkpoint.parent.parent != log_root or not checkpoint.name.startswith("model_") or checkpoint.suffix != ".pt" \
                    or not checkpoint.with_suffix(".npz").is_file():
                raise ValueError("checkpoint does not belong to this recipe's experiment folder")
            argv += ["--resume", str(checkpoint.with_suffix(".npz"))]
        return argv
    argv = ["uv", "run", "--frozen", "--no-sync", "--offline", "python", str(TRAIN_PY),
            "--task", a["task"], "--motor", a["motor"], "--envs", str(config["num_envs"]),
            "--iters", str(config["iterations"]), "--save-interval", str(config["save_interval"]),
            "--seed", str(config["seed"]), "--lr", str(config["learning_rate"]),
            "--device", default_device(), "--log-dir", str(log_dir)]
    if checkpoint is not None:
        checkpoint = Path(checkpoint).resolve()
        if checkpoint.parent.parent != log_root or not checkpoint.name.startswith("model_") or checkpoint.suffix != ".pt":
            raise ValueError("checkpoint does not belong to this recipe's experiment folder")
        argv += ["--resume", str(checkpoint)]
    return argv


def inspect_armature_environment(training_root, demo=False) -> dict:
    """macOS (or forced) readiness check for the armature backend. Read-only, installs nothing."""
    root = Path(training_root).resolve()
    checks = []

    def add(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Mode", True, "Demo: synthetic curves, no training." if demo else "Real local training with armature-sim; no cloud.")
    add("Process control", os.name == "posix", f"{platform.system()}: pause and resume with SIGSTOP / SIGCONT.")
    files_ok = all((root / p).is_file() for p in ("pyproject.toml", "uv.lock"))
    add("Replica training project", files_ok or demo, str(root))
    robot_ok = (root / "src/mjlab_microduck/robot/microduck/scene.xml").is_file()
    add("Robot model files", robot_ok or demo, "scene.xml and scene_walk.xml from the replica")
    uv = shutil.which("uv")
    add("uv", bool(uv) or demo, uv or "uv not found; this tool does not install it.")
    venv = root / ".venv" / "bin" / "python"
    add("Locked Python environment", demo or venv.is_file(), "Run `uv sync --frozen --python 3.12` once in the training folder.")
    lib = library_path()
    add("armature-sim Rust library", demo or lib.is_file(), str(lib) if lib.is_file() else f"{lib} missing: run `cargo build --release` in armature-sim.")
    add("Trainer script", TRAIN_PY.is_file(), str(TRAIN_PY))
    if mlx_enabled():
        mlx_ok = MLX_PYTHON.is_file()
        add("MLX learner (optional)", True,
            f"{MLX_PYTHON} ready for the MLX recipes" if mlx_ok else
            "Not set up; the MLX recipes need it: `uv venv .venv-mlx --python 3.12 && "
            "uv pip install --python .venv-mlx/bin/python mlx numpy` in armature-sim.")
    gpu, versions = None, {}
    device = default_device()
    if not demo and files_ok and uv and venv.is_file():
        probe = ("import json, importlib.metadata as m, torch\n"
                 "v = {}\n"
                 "for n in ['torch', 'rsl-rl-lib', 'mujoco']:\n"
                 "    try: v[n] = m.version(n)\n"
                 "    except m.PackageNotFoundError: pass\n"
                 "print(json.dumps({'mps': torch.backends.mps.is_available(), 'cuda': torch.cuda.is_available(), 'v': v}))")
        try:
            out = subprocess.run([uv, "run", "--frozen", "--no-sync", "--offline", "python", "-c", probe], cwd=root,
                                 text=True, capture_output=True, timeout=120, check=False)
            data = json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 else {}
            versions = data.get("v", {})
            if device == "mps":
                ok = data.get("mps", False)
                gpu = f"{_mac_chip()} (Apple GPU via PyTorch MPS)" if ok else None
            elif device == "cuda":
                ok = data.get("cuda", False)
                gpu = "NVIDIA GPU (CUDA)" if ok else None
            else:
                ok, gpu = bool(data), "CPU only"
            add(f"PyTorch device: {device}", ok, gpu or out.stderr[-800:] or "device not available")
        except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as exc:
            add(f"PyTorch device: {device}", False, str(exc))
    else:
        add(f"PyTorch device: {device}", demo, "Not checked until the items above pass.")
    return {"ready": all(c["ok"] for c in checks), "pause_supported": os.name == "posix",
            "checks": checks, "gpu": gpu, "training_root": str(root), "backend": BACKEND, "device": device,
            "dependency_versions": versions,
            "dependency_versions_source": "installed Python distributions" if versions else "unavailable"}


def _mac_chip() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              timeout=3).stdout.strip() or "Apple Silicon"
    except OSError:
        return "Apple Silicon"


def _process_stopped(pid: int) -> bool:
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=3)
    return out.stdout.strip().startswith("T")


def install(*, force: bool | None = None) -> bool:
    """Patch the Training Studio modules in place. Returns True when the armature backend is primary.

    On macOS the CUDA-only upstream recipes are hidden and the armature environment check is used.
    On Linux the armature recipes are added next to the upstream ones and the upstream check stays,
    unless ARMATURE_STUDIO_ONLY=1 (or force=True) makes armature the only backend.
    """
    sys.path.insert(0, str(STUDIO_DIR))
    from training_studio import commands, config, service  # noqa: E402

    only = force if force is not None else (sys.platform == "darwin" or os.environ.get("ARMATURE_STUDIO_ONLY") == "1")
    ours = armature_recipes(config.DEFAULTS)
    if only:
        config.RECIPES[:] = ours
    else:
        config.RECIPES.extend(ours)
    config.RECIPE_BY_ID.clear()
    config.RECIPE_BY_ID.update({r["id"]: r for r in config.RECIPES})

    upstream_argv = commands.build_train_argv

    def build_train_argv(run, training_root, checkpoint=None):
        recipe = config.RECIPE_BY_ID.get(run.get("recipe_id"))
        if not recipe or recipe.get("backend") != BACKEND:
            return upstream_argv(run, training_root, checkpoint)
        cfg = config.recipe_config(run["recipe_id"], run["config"], run.get("kind", "train"))
        try:
            return build_armature_argv(run, recipe, training_root, checkpoint, config=cfg)
        except ValueError as exc:
            raise config.StudioError(str(exc)) from None

    commands.build_train_argv = build_train_argv
    service.build_train_argv = build_train_argv

    if only:
        service.inspect_environment = inspect_armature_environment

    if sys.platform == "darwin":
        # Offscreen MuJoCo rendering on macOS is CGL; upstream defaults child processes to EGL.
        os.environ["MUJOCO_GL"] = "cgl"
        _patch_macos_process_control(service, config)
    _patch_operations(service, config)
    if os.environ.get("ARMATURE_STUDIO_LANG", "en") == "en":
        _patch_english(service)
    return only


def _patch_english(service):
    """Serve the English copy of the web UI (built from upstream at start-up) and translate the
    run phases / errors the service writes."""
    import re as _re

    from training_studio import server

    here = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(here))
    import build_web_en  # noqa: E402

    web_en = here / "web-en"
    missing = build_web_en.build(STUDIO_DIR / "web", web_en)
    if missing:
        print(f"[armature] {len(missing)} UI segments have no English yet (run studio/build_web_en.py)", flush=True)
    upstream_create = server.create_server

    def create_server(service_obj, host="127.0.0.1", port=8093, *, web_root=None, shared_root=None, token=None):
        return upstream_create(service_obj, host, port, web_root=web_root or web_en,
                               shared_root=shared_root or STUDIO_DIR.parent / "studio" / "web", token=token)

    server.create_server = create_server
    table = json.loads((here / "i18n" / "service_en.json").read_text(encoding="utf-8"))
    exit_code = _re.compile(r"训练进程退出码 (-?\d+)，请查看日志。")

    def tr(text):
        if not isinstance(text, str):
            return text
        if text in table:
            return table[text]
        m = exit_code.fullmatch(text)
        return f"Training process exited with code {m[1]}; see the log." if m else text

    upstream_public = service.StudioService._public

    def public(self, run):
        out = upstream_public(self, run)
        for key in ("phase", "error"):
            if key in out:
                out[key] = tr(out[key])
        if isinstance(out.get("operation"), dict) and "error" in out["operation"]:
            out["operation"]["error"] = tr(out["operation"]["error"])
        return out

    service.StudioService._public = public


def _patch_operations(service, config):
    """Evaluate / export for armature recipes; upstream recipes keep the upstream code path."""
    import zipfile

    Studio = service.StudioService
    upstream = Studio._operation

    def operation(self, run_id, kind, checkpoint):
        run = self._runs[run_id]
        recipe = config.RECIPE_BY_ID.get(run.get("recipe_id"))
        if self.mode == "demo" or not recipe or recipe.get("backend") != BACKEND:
            return upstream(self, run_id, kind, checkpoint)
        a = recipe["armature"]
        uv = ["uv", "run", "--frozen", "--no-sync", "--offline", "python"]
        try:
            folder = self._run_dir(run_id)
            suffix = checkpoint["id"]
            summary = None
            if kind == "evaluate":
                out_dir = folder / "evaluations" / suffix
                out_dir.mkdir(parents=True, exist_ok=True)
                argv = uv + [str(EVAL_PY), "--task", a["task"], "--motor", a["motor"],
                             "--checkpoint", checkpoint["engine_path"], "--output-dir", str(out_dir)]
                if os.environ.get("ARMATURE_STUDIO_REPLICA_EVAL") == "1":
                    argv.append("--replica")
                self._operation_child(run, argv)
                video, result = out_dir / "replay.mp4", out_dir / "evaluation.json"
                if not video.is_file() or not result.is_file():
                    raise RuntimeError("evaluation produced no replay or summary; see the log")
                summary = json.loads(result.read_text(encoding="utf-8"))
                outputs = [video.relative_to(folder).as_posix(), result.relative_to(folder).as_posix()]
                prop = "video_url"
            else:
                out_dir = folder / "exports" / suffix
                out_dir.mkdir(parents=True, exist_ok=True)
                policy = out_dir / "policy.onnx"
                self._operation_child(run, uv + [str(EXPORT_PY), "--task", a["task"], "--motor", a["motor"],
                                                 "--checkpoint", checkpoint["engine_path"], "--onnx-file", str(policy)])
                if not policy.is_file() or policy.stat().st_size == 0:
                    raise RuntimeError("no ONNX file was written")
                provenance = {"backend": "armature-sim", "task": a["task"], "motor": a["motor"], "learner": a.get("learner", "torch"),
                              "task_id": run["task_id"], "recipe_id": run["recipe_id"], "run_id": run_id,
                              "checkpoint": {k: v for k, v in checkpoint.items() if k != "engine_path"},
                              "checkpoint_sha256": self._sha256(Path(checkpoint["engine_path"])),
                              "config": run["config"], "created_at": service.now(),
                              "smoke_test_only": run["kind"] == "smoke",
                              "contract": "61 obs -> 14 joint offsets from HOME, 50 Hz (Pollen / replica layout)",
                              "simulation_only": True}
                evidence = [i for i in run["artifacts"] if i.startswith(f"evaluations/{suffix}/")]
                relative = f"exports/{suffix}/policy-bundle.zip"
                with zipfile.ZipFile(folder / relative, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    zf.writestr("provenance.json", json.dumps(provenance, indent=2))
                    zf.writestr("config.json", json.dumps(run["config"], indent=2))
                    zf.write(policy, "policy.onnx")
                    if (out_dir / "policy.json").is_file():
                        zf.write(out_dir / "policy.json", "policy.json")
                    zf.write(checkpoint["engine_path"], "checkpoint/" + checkpoint["name"])
                    for item in evidence:
                        zf.write(self.artifact_path(run_id, item), "evaluation/" + Path(item).name)
                outputs = [relative]
                prop = "export_url"
            with self._condition:
                for item in outputs:
                    if item not in run["artifacts"]:
                        run["artifacts"].append(item)
                selected = next(c for c in run["checkpoints"] if c["id"] == checkpoint["id"])
                selected[prop] = self._artifact_url(run_id, outputs[0])
                if summary is not None:
                    selected["evaluation_summary"] = summary
                run["operation"].update(status="completed", completed_at=service.now())
                self._log(run, f"{kind} done for {checkpoint['name']}")
        except Exception as exc:
            with self._condition:
                run["operation"].update(status="failed", error=str(exc))
                self._log(run, f"{kind} failed: {exc}")
        finally:
            with self._condition:
                if self._active == run_id:
                    self._active = None
                self._save(run)
                self._condition.notify_all()

    Studio._operation = operation


def _patch_macos_process_control(service, config):
    """Upstream pause only runs on Linux (SIGSTOP confirmed with os.waitid, which Python 3.12 lacks
    on macOS). Same behaviour here, confirmed with `ps`; resume and stop already use killpg."""
    Studio = service.StudioService
    StudioError = config.StudioError

    def pause(self, run_id):
        if self.mode == "demo":
            return upstream_pause(self, run_id)
        with self._condition:
            run = self._get(run_id)
            if run["status"] not in {"starting", "running"} or run_id not in self._children:
                raise StudioError("Only a running job can be paused", 409)
            child = self._children[run_id]
            with self._process_lock(child):
                if self._peek(child) is not None:
                    raise StudioError("The training process has already ended", 409)
                os.killpg(child.pid, signal.SIGSTOP)
            deadline = time.monotonic() + 3
            while not _process_stopped(child.pid):
                if time.monotonic() >= deadline:
                    with self._process_lock(child):
                        if self._peek(child) is None:
                            os.killpg(child.pid, signal.SIGCONT)
                    raise StudioError("Pause was not confirmed; the job was resumed.", 409)
                self._condition.wait(timeout=0.05)
            run.update(status="paused", phase="Paused; the policy stays in memory")
            self._log(run, "Process group stopped with SIGSTOP; resume continues the same process.")
            self._save(run)
            return self._public(run)

    upstream_pause = Studio.pause
    Studio.pause = pause

    @staticmethod
    def group_running(group_id):
        try:
            os.killpg(group_id, 0)
            return True
        except (ProcessLookupError, PermissionError):
            # macOS answers EPERM when the group holds only the unreaped (zombie) leader:
            # nothing is left to signal, so treat the group as gone.
            return False

    Studio._group_running = group_running


__all__ = ["install", "armature_recipes", "build_armature_argv", "inspect_armature_environment", "ROOT"]
