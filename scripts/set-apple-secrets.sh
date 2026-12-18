#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Sets the six GitHub secrets that let the release workflow sign and notarise Geas (the app and the
# CLI). Run it yourself, in your own terminal: it asks for the passwords with hidden input and sends
# them straight to GitHub (gh secret set reads stdin). Nothing is written to disk or to the clipboard.
#
#   scripts/set-apple-secrets.sh ~/Desktop/geas-developer-id.p12 [owner/repo]
#
# Before: Xcode > Settings > Accounts > your team > Manage Certificates > + > Developer ID Application,
# then in Keychain Access export "Developer ID Application: ..." (certificate + private key) as .p12
# with a password of your choice. App-specific password: account.apple.com > Sign-In and Security >
# App-Specific Passwords.
set -euo pipefail

p12="${1:?usage: $0 <certificate.p12> [owner/repo]}"
repo="${2:-armature-ai-labs/geas}"
[ -f "$p12" ] || { echo "no such file: $p12" >&2; exit 1; }
command -v gh >/dev/null || { echo "needs the GitHub CLI (brew install gh) and gh auth login" >&2; exit 1; }
gh auth status >/dev/null 2>&1 || { echo "run gh auth login first" >&2; exit 1; }

ident=$(security find-identity -v -p codesigning | sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' | head -1)
if [ -z "$ident" ]; then
  read -r -p "Signing identity (e.g. Developer ID Application: Your Name (TEAMID)): " ident
fi
team=$(printf '%s' "$ident" | sed -n 's/.*(\([A-Z0-9]\{10\}\))$/\1/p')
[ -n "$team" ] || read -r -p "Apple Team ID (10 characters): " team
read -r -p "Apple ID email for notarisation: " apple_id

read -r -s -p "Password you gave the .p12 export: " p12pass; echo
read -r -s -p "App-specific password (xxxx-xxxx-xxxx-xxxx): " app_pass; echo

# Check the .p12 opens with that password before sending anything.
if ! openssl pkcs12 -in "$p12" -passin fd:3 -noout -legacy 3<<<"$p12pass" 2>/dev/null \
   && ! openssl pkcs12 -in "$p12" -passin fd:3 -noout 3<<<"$p12pass" 2>/dev/null; then
  echo "the .p12 password does not open $p12; nothing was set" >&2; exit 1
fi

echo "Setting secrets on $repo for: $ident (team $team, Apple ID $apple_id)"
base64 -i "$p12" | tr -d '\n' | gh secret set APPLE_CERTIFICATE --repo "$repo"
printf '%s' "$p12pass"  | gh secret set APPLE_CERTIFICATE_PASSWORD --repo "$repo"
printf '%s' "$ident"    | gh secret set APPLE_SIGNING_IDENTITY --repo "$repo"
printf '%s' "$apple_id" | gh secret set APPLE_ID --repo "$repo"
printf '%s' "$app_pass" | gh secret set APPLE_PASSWORD --repo "$repo"
printf '%s' "$team"     | gh secret set APPLE_TEAM_ID --repo "$repo"
unset p12pass app_pass
gh secret list --repo "$repo" | grep APPLE_ || true
echo "Done. You can delete $p12 now (the certificate stays in your keychain)."
