"""Where the service keeps its files: one data folder per user, never inside the app bundle."""
import os
import sys
from pathlib import Path


def data_dir(override=None):
    if override:
        p = Path(override)
    elif os.environ.get("ARMATURE_STUDIO_DATA"):
        p = Path(os.environ["ARMATURE_STUDIO_DATA"])
    elif sys.platform == "darwin":
        p = Path.home() / "Library" / "Application Support" / "Armature Studio"
    elif os.name == "nt":
        p = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "Armature Studio"
    else:
        p = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "armature-studio"
    p.mkdir(parents=True, exist_ok=True)
    return p


def default_ui_dir():
    """The UI folder next to the service in a checkout (service/../ui)."""
    return Path(__file__).resolve().parent.parent.parent / "ui"
