"""Tasks for the Python tools: a built-in name ("velocity") or a task file (docs/task-files.md).

geas-core reads the files; nothing here knows what is in them. No torch, no MLX.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from functools import lru_cache
from pathlib import Path

from armature_np import ROOT, _load, default_lib_path

MODELS = ROOT / "third_party/microduck-replica/software/training/src/mjlab_microduck/robot/microduck"


@lru_cache
def task_info(task: str) -> dict:
    """name, title, kind ("walk" or "get-up"), iterations, last_stage, command ranges. ValueError if it is not right."""
    lib = _load(default_lib_path())
    if not hasattr(lib, "ae_task_info"):
        raise ValueError(f"{default_lib_path()} is too old for task files: cargo build --release")
    lib.ae_task_info.argtypes = [ctypes.c_char_p]
    lib.ae_task_info.restype = ctypes.c_void_p
    lib.ae_string_free.argtypes = [ctypes.c_void_p]
    p = lib.ae_task_info(task.encode())
    info = json.loads(ctypes.string_at(p))
    lib.ae_string_free(p)
    if "error" in info:
        raise ValueError(info["error"])
    return info


def is_walk(task: str) -> bool:
    return task_info(task)["kind"] == "walk"


def scene(task: str) -> Path:
    """Walking uses the replica's walk model; getting up needs the all-collisions model."""
    return MODELS / ("scene_walk.xml" if is_walk(task) else "scene.xml")


def _task(value: str) -> str:
    # The tools run from other folders, so a relative path counts from the workspace.
    if value.endswith(".toml") and not Path(value).is_absolute():
        value = str(ROOT / value)
    try:
        task_info(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return value


def _walk(value: str) -> str:
    value = _task(value)
    if not is_walk(value):
        raise argparse.ArgumentTypeError(f"{task_info(value)['name']} is not a walking task")
    return value


def add_task_arg(ap: argparse.ArgumentParser, walk_only: bool = False, **kw) -> None:
    kw.setdefault("help", "built-in task or task file (.toml); list them with: geas tasks")
    ap.add_argument("--task", type=_walk if walk_only else _task, **kw)
