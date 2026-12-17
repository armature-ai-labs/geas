#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fetch the microDuck replica (robot models, servo parameters, PyTorch tools) at the commit CI pins,
# into third_party/microduck-replica (sparse: software/training only). Does nothing if present.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPLICA_REPO=$(awk '/REPLICA_REPO:/ {print $2}' "$ROOT/.github/workflows/ci.yml")
REPLICA_SHA=$(awk '/REPLICA_SHA:/ {print $2}' "$ROOT/.github/workflows/ci.yml")
R="$ROOT/third_party/microduck-replica"
if [ -d "$R/software/training/src" ]; then
  echo "replica: already at $R"
  exit 0
fi
echo "replica: fetching $REPLICA_REPO @ ${REPLICA_SHA:0:7} (software/training only)"
mkdir -p "$R"
cd "$R"
git init -q
git remote add origin "https://github.com/$REPLICA_REPO"
git sparse-checkout set software/training
git fetch -q --depth 1 origin "$REPLICA_SHA"
git checkout -q FETCH_HEAD
