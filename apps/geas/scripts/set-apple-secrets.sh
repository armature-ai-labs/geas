#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Sets the four GitHub secrets that let the release workflow sign Armature Studio with the team's
# Developer ID: APPLE_CERTIFICATE, APPLE_CERTIFICATE_PASSWORD, APPLE_SIGNING_IDENTITY, APPLE_TEAM_ID.
# Notarisation uses an App Store Connect API key instead: scripts/set-apple-api-key.sh sets the other three.
# Run it yourself, in your own terminal: it asks for the password with hidden input and sends it straight to
# GitHub (gh secret set reads stdin). Passwords never touch disk or the clipboard; a .p12 built from a key
# folder lives only until the script ends. (Adapted from armature-ai-labs/geas and Armature-Duck-2.0.)
#
#   scripts/set-apple-secrets.sh "$HOME/Downloads/Armature Lab/.geas-signing"   (developer-id.key + .cer; builds the .p12)
#   scripts/set-apple-secrets.sh ~/Desktop/developer-id.p12 [owner/repo]
#
# Before: Xcode > Settings > Accounts > your team > Manage Certificates > + > Developer ID Application,
# then in Keychain Access export "Developer ID Application: ..." (certificate + private key) as .p12
# with a password of your choice.
set -euo pipefail

src="${1:?usage: $0 <certificate.p12 | folder with developer-id.key and developerID_application.cer> [owner/repo]}"
repo="${2:-armature-ai-labs/armature-studio}"
umask 077
tmp=""
cleanup() { [ -n "$tmp" ] && rm -f "$tmp" "$tmp.pem"; }
trap cleanup EXIT
command -v gh >/dev/null || { echo "needs the GitHub CLI (brew install gh) and gh auth login" >&2; exit 1; }
gh auth status >/dev/null 2>&1 || { echo "run gh auth login first" >&2; exit 1; }

ident=$(security find-identity -v -p codesigning | sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' | head -1)
if [ -z "$ident" ]; then
  read -r -p "Signing identity (e.g. Developer ID Application: Your Name (TEAMID)): " ident
fi
team=$(printf '%s' "$ident" | sed -n 's/.*(\([A-Z0-9]\{10\}\))$/\1/p')
[ -n "$team" ] || read -r -p "Apple Team ID (10 characters): " team

if [ -d "$src" ]; then
  # Build the .p12 from the key and certificate (the developer.apple.com route), with a new password.
  key="$src/developer-id.key"; cer="$src/developerID_application.cer"
  [ -f "$key" ] && [ -f "$cer" ] || { echo "$src needs developer-id.key and developerID_application.cer" >&2; exit 1; }
  read -r -s -p "New password for the .p12 (kept only as a GitHub secret): " p12pass; echo
  read -r -s -p "Same password again: " again; echo
  [ -n "$p12pass" ] && [ "$p12pass" = "$again" ] || { echo "passwords empty or different; nothing was set" >&2; exit 1; }
  unset again
  tmp="$(mktemp "$src/p12.XXXXXX")"
  # /usr/bin/openssl (LibreSSL) writes the SHA1/3DES .p12 that macOS's `security import` reads.
  /usr/bin/openssl x509 -inform der -in "$cer" -out "$tmp.pem"
  /usr/bin/openssl pkcs12 -export -inkey "$key" -in "$tmp.pem" -name "$(/usr/bin/openssl x509 -in "$tmp.pem" -noout -subject | sed -n 's/.*CN *= *\([^,\/]*\).*/\1/p')" \
    -out "$tmp" -passout fd:3 3<<<"$p12pass"
  rm -f "$tmp.pem"
  p12="$tmp"
else
  p12="$src"
  [ -f "$p12" ] || { echo "no such file: $p12" >&2; exit 1; }
  read -r -s -p "Password you gave the .p12 export: " p12pass; echo
fi

# Check the .p12 opens with that password before sending anything.
if ! /usr/bin/openssl pkcs12 -in "$p12" -passin fd:3 -noout 3<<<"$p12pass" 2>/dev/null; then
  echo "the .p12 password does not open $p12; nothing was set" >&2; exit 1
fi

echo "Setting secrets on $repo for: $ident (team $team)"
base64 -i "$p12" | tr -d '\n' | gh secret set APPLE_CERTIFICATE --repo "$repo"
printf '%s' "$p12pass"  | gh secret set APPLE_CERTIFICATE_PASSWORD --repo "$repo"
printf '%s' "$ident"    | gh secret set APPLE_SIGNING_IDENTITY --repo "$repo"
printf '%s' "$team"     | gh secret set APPLE_TEAM_ID --repo "$repo"
unset p12pass
gh secret list --repo "$repo" | grep APPLE_ || true
[ -n "$tmp" ] && echo "Done. The .p12 was temporary and is deleted." || echo "Done. You can delete $p12 now (the certificate stays in your keychain)."
