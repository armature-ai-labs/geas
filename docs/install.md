# Installing Geas from a release

Releases: https://github.com/armature-ai-labs/geas/releases

## Homebrew (Mac and Linux)

```bash
brew trust armature-ai-labs/tap                   # Homebrew 7 asks before using a third-party tap
brew install armature-ai-labs/tap/geas            # the geas CLI (macOS arm64, Linux x86-64)
geas init                                         # your workspace in ~/geas, then its setup
brew install --cask armature-ai-labs/tap/geas     # the desktop app (macOS)
```

`geas init --no-torch` skips the PyTorch env (about 2 GB); `--serve` adds the `geas serve` env;
`geas init <folder>` puts the workspace elsewhere (then run geas inside it or set GEAS_ROOT).
`geas init` needs 0.1.3 or later; with 0.1.2 follow the commands the formula prints.

## Mac (Apple silicon), from the release files

1. Download `geas-<version>-macos-arm64.tar.gz` and `Geas-<version>-macos-arm64.dmg`.
2. Unpack the workspace where you want your runs to live, and set it up once:
   ```bash
   tar -xzf geas-<version>-macos-arm64.tar.gz -C ~
   cd ~/geas-<version>-macos-arm64
   scripts/setup.sh            # robot models, MLX env, PyTorch env (about 2 GB), geas doctor
   target/release/geas validate
   ```
   Needs git and [uv](https://docs.astral.sh/uv/). `--no-torch` skips the PyTorch env;
   `--serve` adds the `geas serve` env.
3. Open the .dmg and drag Geas to Applications. Releases from 0.1.2 on are signed and notarised,
   so it opens normally. (Older or self-built copies: open once, then System Settings > Privacy &
   Security > Open Anyway.)
4. In the app, open Train: it asks for the workspace folder once. Paste the path of the folder from step 2.

## Linux (x86-64)

Same workspace bundle, `geas-<version>-linux-x86_64.tar.gz`, then `scripts/setup.sh`. Training uses
CPU physics with the PyTorch learner (CUDA if present). The desktop app for Linux is
`Geas-<version>-linux-x86_64.AppImage` (or the `.deb`).

## Windows

`Geas-<version>-windows-x64.msi` (or `-setup.exe`) installs the desktop app: robots, model routing
and logs. It is not code-signed yet: choose More info, then Run anyway. Training and serving need
the `geas` CLI, which runs on macOS and Linux.

## From source

```bash
git clone https://github.com/armature-ai-labs/geas && cd geas
cargo build --release --workspace
scripts/setup.sh
```

Check a download against `SHA256SUMS.txt`: `shasum -a 256 -c SHA256SUMS.txt --ignore-missing`.
