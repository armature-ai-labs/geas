"""Start the Training Studio with the armature-sim backend.

  cd armature-sim/third_party/microduck-replica/software/training
  .venv/bin/python ../../../../studio/run_studio.py --open

On a Mac this shows only the armature-sim recipes (Apple GPU). On Linux it adds them next to the
upstream CUDA recipes; set ARMATURE_STUDIO_ONLY=1 to show only ours. Needs the replica's
software/training-studio and software/studio folders (git sparse-checkout add ...).
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import armature_studio  # noqa: E402

armature_studio.install()
sys.argv[0] = str(armature_studio.STUDIO_DIR / "run.py")
if "--training-root" not in sys.argv:
    sys.argv += ["--training-root", str(armature_studio.TRAINING_ROOT)]
if "--state-dir" not in sys.argv:
    sys.argv += ["--state-dir", str(HERE / "state")]
import runpy  # noqa: E402

os.chdir(armature_studio.STUDIO_DIR)
runpy.run_path(str(armature_studio.STUDIO_DIR / "run.py"), run_name="__main__")
