"""Entry point for the folder build (PyInstaller --onedir). Same as python -m armature_service."""
import sys

from armature_service.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
