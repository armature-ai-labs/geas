#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Set one version everywhere: the workspace crates and their Cargo.lock, and the desktop app in apps/geas
# (its version.py: tauri.conf.json, Cargo.toml and Cargo.lock, package.json, the service), and date
# CHANGELOG.md's Unreleased section.   scripts/set-version.sh 0.1.0-alpha.2
set -euo pipefail
V="${1:?usage: scripts/set-version.sh X.Y.Z[-pre]}"
[[ "$V" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]] || { echo "not a semver version: $V"; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
for f in crates/*/Cargo.toml; do
  # The first `version = ` line is the package's own.
  awk -v v="$V" '!done && /^version = "/ { print "version = \"" v "\""; done=1; next } { print }' "$f" > "$f.tmp" && mv "$f.tmp" "$f"
done
# Internal path dependencies carry the exact version (needed by crates.io).
for f in crates/*/Cargo.toml; do
  awk -v v="$V" '/path = "\.\.\/geas-/ { sub(/version = "=[^"]*"/, "version = \"=" v "\"") } { print }' "$f" > "$f.tmp" && mv "$f.tmp" "$f"
done
cargo update -q --workspace
python3 apps/geas/scripts/version.py set "$V"
grep -h '^version = ' crates/*/Cargo.toml | sort | uniq -c
python3 apps/geas/scripts/version.py check
echo "CHANGELOG.md's Unreleased section is now [$V]: check it, commit, and tag v$V (see docs/releasing.md)."
