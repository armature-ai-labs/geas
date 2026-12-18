# Installing Geas from a release

Releases: https://github.com/armature-ai-labs/geas/releases

## Mac (Apple silicon)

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
4. In the app, Setup asks for the workspace folder: paste the path of the folder from step 2.

## Linux (x86-64)

Same workspace bundle, `geas-<version>-linux-x86_64.tar.gz`, then `scripts/setup.sh`. Training uses
CPU physics with the PyTorch learner (CUDA if present). There is no Linux desktop app yet.

## From source

```bash
git clone https://github.com/armature-ai-labs/geas && cd geas
cargo build --release --workspace
scripts/setup.sh
```

Check a download against `SHA256SUMS.txt`: `shasum -a 256 -c SHA256SUMS.txt --ignore-missing`.
