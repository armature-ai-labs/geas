# Releasing Geas

One version covers the crates, the `geas` CLI and the desktop app. Tags are `vX.Y.Z`; anything with
a suffix (`v0.2.0-rc.1`) is published as a pre-release. 0.1.0 (17 Dec 2026) is the first public
release.

## Cut a release

1. Set the version everywhere (crates, the app in apps/geas, the Cargo.lock files) and date the
   changelog's Unreleased section:
   ```bash
   scripts/set-version.sh 0.1.1
   ```
2. Check the new `## [0.1.1] - YYYY-MM-DD` section in `CHANGELOG.md` (the app shows it under
   Settings > About as "What's new") and update the links at the bottom.
3. `main` only changes through pull requests (no one can bypass this, admins included), so the
   release commit goes through one. Commit on a branch, open a PR and merge it once the `CLA` and
   other checks pass, then tag the merged commit on `main` and push the tag:
   ```bash
   git switch -c release-0.1.1
   git commit -am "Release 0.1.1"
   git push -u origin release-0.1.1
   gh pr create --fill
   gh pr checks --watch && gh pr merge --merge
   # after the merge:
   git switch main && git pull --ff-only
   git tag -a v0.1.1 -m "Geas 0.1.1"
   git push origin v0.1.1
   ```
4. `.github/workflows/release.yml` checks that the tag, the sources and the changelog agree, builds
   and checks the CLI on macOS and Linux (`geas validate`), builds the desktop app for macOS (signed,
   notarised and checked by Gatekeeper), Windows and Linux, and publishes the release with the changelog section as notes and `SHA256SUMS.txt`. About 20-30 minutes.

To build the same files without releasing: Actions > release > Run workflow (artifacts are kept on
the run for 90 days).

## What a release contains

| File | Contents |
|---|---|
| `geas-<v>-macos-arm64.tar.gz` | the workspace at the tag (`git archive`) plus `target/release/geas` and `libgeas_core.dylib`, with GPU physics |
| `geas-<v>-linux-x86_64.tar.gz` | the same with `libgeas_core.so` (CPU physics) |
| `Geas-<v>-macos-arm64.dmg`, `.app.zip` | the desktop app (apps/geas) for Apple silicon, signed and notarised |
| `Geas-<v>-windows-x64.msi`, `-setup.exe` | the desktop app for Windows (not code-signed yet) |
| `Geas-<v>-linux-x86_64.AppImage`, `.deb` | the desktop app for Linux |
| `SHA256SUMS.txt` | checksums |

Not shipped: the microDuck replica (fetched by `scripts/setup.sh` at the pinned commit), Python
environments, model weights, runs.

## Signing the Mac app

The desktop app job needs these repository secrets and fails without them (Apple Developer Program
membership needed): `APPLE_CERTIFICATE` (base64 .p12 of a Developer ID Application
certificate), `APPLE_CERTIFICATE_PASSWORD`, `APPLE_SIGNING_IDENTITY`, `APPLE_ID`, `APPLE_PASSWORD`
(app-specific password), `APPLE_TEAM_ID`. `scripts/set-apple-secrets.sh <cert.p12>` sets all six from your terminal (hidden
prompts for the two passwords). With them the workflow also signs and notarises the CLI binaries. Notarisation can use an App Store
Connect API key instead of the Apple ID and app-specific password: `scripts/set-apple-api-key.sh
AuthKey_<KEYID>.p8` checks the key with Apple and sets `APPLE_API_KEY_P8`, `APPLE_API_KEY_ID` and
`APPLE_API_ISSUER`. The desktop app is notarised with the key, so the app job needs those three.

5. Point the Homebrew tap at the release: `scripts/update-tap.sh 0.1.1` (updates and pushes
   armature-ai-labs/homebrew-tap; `brew upgrade geas` then installs it).
6. Publish the crates, in dependency order, from a clean checkout of the tag:
   ```bash
   cargo publish -p geas-gpu && cargo publish -p geas-core && cargo publish -p geas-robot && cargo publish -p geas-cli
   ```
   (`geas-bench` is not published.)

## Later

- Code-signing the Windows app.
