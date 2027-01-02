#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the Geas desktop app from this commit, signed and with its own version (0.3.0-dev.64), and install it in place of
# the Geas that is in Applications.   scripts/mac-app.sh [--build]      See docs/releasing.md.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ "$(uname)" = Darwin ] || { echo "This builds the Mac app, on a Mac."; exit 2; }
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "There are changes that are not committed. Commit them first: a version has to lead back to one commit."; exit 2
fi
GEAS_VERSION="$(python3 apps/geas/scripts/version.py build)"
GEAS_COMMIT="$(git rev-parse HEAD)"
ID="${APPLE_SIGNING_IDENTITY:-$(security find-identity -v -p codesigning | sed -n 's/.*"\(Developer ID Application: .*\)"/\1/p' | head -1)}"
if [ -z "$ID" ]; then
  echo "No Developer ID certificate found: the app will not be signed, and macOS may keep it off the local network."; ID="-"
fi
export GEAS_VERSION GEAS_COMMIT APPLE_SIGNING_IDENTITY="$ID"
echo "Geas $GEAS_VERSION (commit ${GEAS_COMMIT:0:10})"
cd apps/geas/app
[ -d node_modules ] || npm ci --include=dev
npx tauri build --bundles app --config "{\"version\":\"$GEAS_VERSION\"}"
APP="${CARGO_TARGET_DIR:-$PWD/src-tauri/target}/release/bundle/macos/Geas.app"
codesign --verify --deep --strict "$APP"
"$APP/Contents/MacOS/armature-studio" --smoke-test
if [ "${1:-}" = --build ]; then echo "Built $APP"; exit 0; fi
TO="/Applications/Geas.app"
if pgrep -qf "$TO/Contents/MacOS/"; then echo "Geas is running. Quit it (with your robots at rest), then run this again."; exit 3; fi
if [ -d "$TO" ]; then
  OLD="$(defaults read "$TO/Contents/Info" CFBundleShortVersionString 2>/dev/null || echo old)"
  mv "$TO" "$HOME/.Trash/Geas $OLD $(date +%H%M%S).app"
fi
ditto "$APP" "$TO"
echo "Installed Geas $GEAS_VERSION in Applications${OLD:+ (Geas $OLD is in the Trash)}."
