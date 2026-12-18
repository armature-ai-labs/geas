# Releasing Geas

One version covers the crates, the `geas` CLI and the desktop app. Tags are `vX.Y.Z`; anything with
a suffix (`v0.2.0-rc.1`) is published as a pre-release. 0.1.0 (17 Dec 2026) is the first public
release.

## Cut a release

1. Set the version everywhere (crates, app, both Cargo.lock files):
   ```bash
   scripts/set-version.sh 0.1.1
   ```
2. In `CHANGELOG.md`, move the `[Unreleased]` notes into a `## [0.1.1] - YYYY-MM-DD`
   section and update the links at the bottom.
3. Commit, tag and push:
   ```bash
   git commit -am "Release 0.1.1"
   git tag -a v0.1.1 -m "Geas 0.1.1"
   git push origin main v0.1.1
   ```
4. `.github/workflows/release.yml` checks that the tag, the sources and the changelog agree, builds
   and checks the CLI on macOS and Linux (`geas validate`), builds the app and .dmg, and publishes the
   release with the changelog section as notes and `SHA256SUMS.txt`. About 20-30 minutes.

To build the same files without releasing: Actions > release > Run workflow (artifacts are kept on
the run for 90 days).

## What a release contains

| File | Contents |
|---|---|
| `geas-<v>-macos-arm64.tar.gz` | the workspace at the tag (`git archive`) plus `target/release/geas` and `libgeas_core.dylib`, with GPU physics |
| `geas-<v>-linux-x86_64.tar.gz` | the same with `libgeas_core.so` (CPU physics) |
| `Geas-<v>-macos-arm64.dmg`, `.app.zip` | the desktop app |
| `SHA256SUMS.txt` | checksums |

Not shipped: the microDuck replica (fetched by `scripts/setup.sh` at the pinned commit), Python
environments, model weights, runs.

## Signing the Mac app

Without secrets the app is ad-hoc signed; users allow it once in System Settings. For a signed and
notarized app, add these repository secrets (Apple Developer Program membership needed); the
workflow uses them when present: `APPLE_CERTIFICATE` (base64 .p12 of a Developer ID Application
certificate), `APPLE_CERTIFICATE_PASSWORD`, `APPLE_SIGNING_IDENTITY`, `APPLE_ID`, `APPLE_PASSWORD`
(app-specific password), `APPLE_TEAM_ID`. `scripts/set-apple-secrets.sh <cert.p12>` sets all six from your terminal (hidden
prompts for the two passwords). With them the workflow also signs and notarises the CLI binaries. Notarisation can use an App Store
Connect API key instead of the Apple ID and app-specific password: `scripts/set-apple-api-key.sh
AuthKey_<KEYID>.p8` checks the key with Apple and sets `APPLE_API_KEY_P8`, `APPLE_API_KEY_ID` and
`APPLE_API_ISSUER`; the workflow prefers the key when those exist.

5. Point the Homebrew tap at the release: `scripts/update-tap.sh 0.1.1` (updates and pushes
   armature-ai-labs/homebrew-tap; `brew upgrade geas` then installs it).
6. Publish the crates, in dependency order, from a clean checkout of the tag:
   ```bash
   cargo publish -p geas-gpu && cargo publish -p geas-core && cargo publish -p geas-cli
   ```
   (`geas-bench` is not published.)

## Later

- Linux and Windows desktop builds, an app updater, and a Homebrew tap once the repo is public.
