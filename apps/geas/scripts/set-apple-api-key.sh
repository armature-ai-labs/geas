#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Notarisation with an App Store Connect API key instead of an Apple ID + app-specific password.
# Run it yourself, in your own terminal. It checks the key with Apple (notarytool history), then sets
# APPLE_API_KEY_P8 (the key file's contents), APPLE_API_KEY_ID and APPLE_API_ISSUER on GitHub. The desktop
# release workflow notarises with them; the signing secrets come from scripts/set-apple-secrets.sh.
# (Adapted from armature-ai-labs/geas and Armature-Duck-2.0.)
#
#   scripts/set-apple-api-key.sh ~/Downloads/AuthKey_ABCDE12345.p8 [owner/repo]
#
# The key: appstoreconnect.apple.com > Users and Access > Integrations > App Store Connect API >
# Team Keys > + (access: Developer). Download it once; the Issuer ID is shown above the keys table.
set -euo pipefail

p8="${1:?usage: $0 <AuthKey_KEYID.p8> [owner/repo]}"
repo="${2:-armature-ai-labs/armature-studio}"
[ -f "$p8" ] || { echo "no such file: $p8" >&2; exit 1; }
command -v gh >/dev/null || { echo "needs the GitHub CLI (brew install gh) and gh auth login" >&2; exit 1; }
gh auth status >/dev/null 2>&1 || { echo "run gh auth login first" >&2; exit 1; }

key_id=$(basename "$p8" | sed -n 's/^AuthKey_\([A-Z0-9]\{10\}\)\.p8$/\1/p')
[ -n "$key_id" ] || read -r -p "Key ID (10 characters, from the keys table): " key_id
read -r -p "Issuer ID (the UUID above the keys table): " issuer
[[ "$issuer" =~ ^[0-9a-fA-F-]{36}$ ]] || { echo "that does not look like an Issuer ID (a 36-character UUID)" >&2; exit 1; }

echo "Checking the key with Apple's notary service..."
if ! xcrun notarytool history --key "$p8" --key-id "$key_id" --issuer "$issuer" >/dev/null 2>"${TMPDIR:-/tmp}/notary-check.$$"; then
  cat "${TMPDIR:-/tmp}/notary-check.$$" >&2; rm -f "${TMPDIR:-/tmp}/notary-check.$$"
  echo "Apple did not accept this key, Key ID or Issuer ID; nothing was set" >&2; exit 1
fi
rm -f "${TMPDIR:-/tmp}/notary-check.$$"
echo "Apple accepted the key."

gh secret set APPLE_API_KEY_P8 --repo "$repo" < "$p8"
printf '%s' "$key_id" | gh secret set APPLE_API_KEY_ID --repo "$repo"
printf '%s' "$issuer" | gh secret set APPLE_API_ISSUER --repo "$repo"
gh secret list --repo "$repo" | grep APPLE_ || true
echo "Done. Keep $p8 somewhere safe (Apple lets you download it only once), or delete it: GitHub has it."
