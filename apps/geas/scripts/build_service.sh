#!/usr/bin/env bash
# Builds the local service as a folder (service/dist/armature-service/) for the desktop app to bundle.
# A folder build, not one file: a one-file build unpacks unsigned code at launch, which macOS blocks.
# On macOS, when APPLE_SIGNING_IDENTITY is set, every binary in the folder is signed with the hardened runtime
# and a secure timestamp, then the signed build must pass its smoke test.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install --quiet -r service/requirements.txt "pyinstaller>=6.10"
rm -rf service/dist service/build

# Build info shown in Settings > About and written to the log: the commit, when it was built, and the release tag
# when the Release workflow builds it (ARMATURE_RELEASE_TAG). Without a tag it is a local build.
commit=$(git rev-parse --short=10 "${GITHUB_SHA:-HEAD}" 2>/dev/null || echo "")
built=$(date -u +%Y-%m-%dT%H:%M:%SZ)
python - "$commit" "$built" "${ARMATURE_RELEASE_TAG:-}" > service/armature_service/_build.py <<'PY'
import sys
commit, built, tag = sys.argv[1:4]
print("# Written by scripts/build_service.sh; not in git.")
print(f"BUILD = {{'commit': {commit or None!r}, 'built': {built!r}, 'tag': {tag or None!r}, "
      f"'source': {'release' if tag else 'local build'!r}}}")
PY
trap 'rm -f service/armature_service/_build.py' EXIT

python -m PyInstaller --noconfirm --clean --onedir --name armature-service \
  --distpath service/dist --workpath service/build --specpath service/build \
  --paths service --hidden-import armature_service._build --collect-submodules aiohttp --exclude-module pkg_resources --exclude-module setuptools \
  --exclude-module tkinter service/run_service.py
out=service/dist/armature-service
exe="$out/armature-service"; [ -f "$exe.exe" ] && exe="$exe.exe"

if [ "$(uname)" = "Darwin" ]; then
  # Tauri copies bundled resources without their symlinks. A framework Python (python.org, Homebrew,
  # actions/setup-python) leaves links in Python.framework, and the copies then fail notarisation.
  links=$(find "$out" -type l)
  if [ -n "$links" ]; then
    echo "::error::the service folder has symlinks, which the app bundle would turn into broken copies:"
    echo "$links"
    echo "Build with a standalone Python instead, e.g. uv venv --seed --python 3.12 --python-preference only-managed"
    exit 1
  fi
fi

if [ "$(uname)" = "Darwin" ] && [ -n "${APPLE_SIGNING_IDENTITY:-}" ]; then
  echo "Signing every binary in $out"
  n=0
  # Libraries first, the executable last.
  while IFS= read -r -d '' f; do
    if file -b "$f" | grep -q "Mach-O"; then
      codesign --force --options runtime --timestamp --sign "$APPLE_SIGNING_IDENTITY" "$f"; n=$((n+1))
    fi
  done < <(find "$out" -type f ! -path "$exe" -print0)
  codesign --force --options runtime --timestamp --sign "$APPLE_SIGNING_IDENTITY" "$exe"
  codesign --verify --strict --verbose=1 "$exe"
  echo "Signed $((n+1)) binaries"
  unsigned=$(find "$out" -type f -print0 | xargs -0 file | grep Mach-O | cut -d: -f1 | while read -r f; do
    codesign -dv "$f" 2>&1 | grep -q "flags=.*runtime" || echo "$f"; done)
  [ -z "$unsigned" ] || { echo "::error::not signed with the hardened runtime:"; echo "$unsigned"; exit 1; }
fi

"$exe" --smoke-test --ui ui
