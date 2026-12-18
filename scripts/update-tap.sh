#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Point the Homebrew tap (armature-ai-labs/homebrew-tap) at a published release: version, URLs and
# SHA-256 of the CLI bundles and the app .dmg, from the release's SHA256SUMS.txt. Run after the
# release workflow has published, then `brew update && brew upgrade geas` picks it up.
#
#   scripts/update-tap.sh 0.1.3 [path to a homebrew-tap checkout]
set -euo pipefail
v="${1:?usage: $0 <version> [tap checkout]}"
tap="${2:-$(cd "$(dirname "$0")/../.." && pwd)/homebrew-tap}"
base="https://github.com/armature-ai-labs/geas/releases/download/v$v"
sums="$(curl -fsSL "$base/SHA256SUMS.txt")" || { echo "no SHA256SUMS.txt for v$v (is the release published?)" >&2; exit 1; }
sum() { awk -v f="$1" '$2==f {print $1}' <<<"$sums"; }
mac="$(sum "geas-$v-macos-arm64.tar.gz")"; lin="$(sum "geas-$v-linux-x86_64.tar.gz")"; dmg="$(sum "Geas-$v-macos-arm64.dmg")"
[ -n "$mac" ] && [ -n "$lin" ] && [ -n "$dmg" ] || { echo "SHA256SUMS.txt is missing a file for v$v" >&2; exit 1; }
[ -d "$tap/.git" ] || git clone -q https://github.com/armature-ai-labs/homebrew-tap "$tap"
cd "$tap"
git pull -q --ff-only
python3 - "$v" "$mac" "$lin" "$dmg" <<'EOF'
import re, sys
v, mac, lin, dmg = sys.argv[1:]
f = open("Formula/geas.rb").read()
f = re.sub(r"/v[0-9][^/]*/geas-[^/\"]*-macos-arm64\.tar\.gz", f"/v{v}/geas-{v}-macos-arm64.tar.gz", f)
f = re.sub(r"/v[0-9][^/]*/geas-[^/\"]*-linux-x86_64\.tar\.gz", f"/v{v}/geas-{v}-linux-x86_64.tar.gz", f)
f = re.sub(r'(macos-arm64\.tar\.gz"\n\s*sha256 ")[0-9a-f]{64}', r"\g<1>" + mac, f)
f = re.sub(r'(linux-x86_64\.tar\.gz"\n\s*sha256 ")[0-9a-f]{64}', r"\g<1>" + lin, f)
open("Formula/geas.rb", "w").write(f)
c = open("Casks/geas.rb").read()
c = re.sub(r'version "[^"]*"', f'version "{v}"', c, count=1)
c = re.sub(r'sha256 "[0-9a-f]{64}"', f'sha256 "{dmg}"', c, count=1)
open("Casks/geas.rb", "w").write(c)
EOF
grep -c "$v" Formula/geas.rb Casks/geas.rb
git add Formula/geas.rb Casks/geas.rb
git commit -q -m "geas $v" && git push -q && echo "tap updated to $v"
