#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Set one version everywhere: the workspace crates, the desktop app (Cargo.toml, tauri.conf.json,
# package.json) and both Cargo.lock files.   scripts/set-version.sh 0.1.0-alpha.2
set -euo pipefail
V="${1:?usage: scripts/set-version.sh X.Y.Z[-pre]}"
[[ "$V" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]] || { echo "not a semver version: $V"; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
for f in crates/*/Cargo.toml apps/geas-desktop/src-tauri/Cargo.toml; do
  # The first `version = ` line is the package's own.
  awk -v v="$V" '!done && /^version = "/ { print "version = \"" v "\""; done=1; next } { print }' "$f" > "$f.tmp" && mv "$f.tmp" "$f"
done
# Internal path dependencies carry the exact version (needed by crates.io).
for f in crates/*/Cargo.toml; do
  awk -v v="$V" '/path = "\.\.\/geas-/ { sub(/version = "=[^"]*"/, "version = \"=" v "\"") } { print }' "$f" > "$f.tmp" && mv "$f.tmp" "$f"
done
for f in apps/geas-desktop/src-tauri/tauri.conf.json apps/geas-desktop/package.json; do
  awk -v v="$V" '!done && /^  "version": "/ { sub(/"version": "[^"]*"/, "\"version\": \"" v "\""); done=1 } { print }' "$f" > "$f.tmp" && mv "$f.tmp" "$f"
done
# package-lock.json: the root package's two version fields (in its first 10 lines).
L=apps/geas-desktop/package-lock.json
awk -v v="$V" 'NR<=10 && /^ *"version": "/ { sub(/"version": "[^"]*"/, "\"version\": \"" v "\"") } { print }' "$L" > "$L.tmp" && mv "$L.tmp" "$L"
cargo update -q --workspace
(cd apps/geas-desktop/src-tauri && cargo update -q --workspace)
grep -h '^version = ' crates/*/Cargo.toml apps/geas-desktop/src-tauri/Cargo.toml | sort | uniq -c
grep -h '"version"' apps/geas-desktop/src-tauri/tauri.conf.json apps/geas-desktop/package.json
echo "Now add a '## [$V]' section to CHANGELOG.md, commit, and tag v$V (see docs/releasing.md)."
