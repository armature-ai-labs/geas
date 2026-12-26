# Armature Studio

> **Moved into Geas (20 Dec 2026).** This folder is becoming the one Geas desktop app: robots, teaching, runs,
> serving and agents in one place. Armature Studio 0.3.x installers stay on the
> [old releases page](https://github.com/armature-ai-labs/armature-studio/releases) until the first Geas app
> release replaces them, and installed copies keep checking that page for updates until then.

One desktop app for every robot and arm at [Armature AI Labs](https://github.com/armature-ai-labs): set up,
calibrate, operate, debug and read the logs of the microDuck, SO-101 arms, the AgileX Piper with its 7-DOF leader,
Hiwonder SO-101 arms, and, as they arrive, the SO-102 and the I2RT YAM. Mac, Windows and Linux.

## What it does today

- **microDuck:** add a duck by its address (a read-only check first: nothing on the duck changes), give it a
  nickname, see whether it answers and which Studio version it runs, and open its own Studio in a window of the app.
  Several ducks at once.
- **Stopping:** an E-STOP for each duck whose Studio is open, and Stop all for everything (details under Safety).
- **Models** (desktop app): which AI model would handle a robot's request, where it runs (on the robot, an edge box,
  the cloud or the browser), the expected latency, the fallback chain and why every other model was ruled out.
  Routing by [Commutator](https://github.com/armature-ai-labs/geas/tree/main/commutator), Armature's AI gateway for robots. Cloud
  API keys stay in the computer's keychain. It decides only: nothing is sent to a model yet.
- **Logs & debug:** one timeline for Studio and every device, including every stop and every routing decision.
- **Versions:** the version is at the bottom of the sidebar; Settings → About shows the build and what's new, and
  Studio tells you when a newer release is out.

**Coming next:** SO-101 arms (USB discovery, nicknames, calibration, teleop, several pairs at once), then the Piper
with its 7-DOF leader and Hiwonder arms; a live 3D view (depth cameras fused into one point cloud, with the robot
pose drawn in), camera calibration, recording LeRobot datasets, and YAM teleop. The plan and the decisions behind
it: [docs/architecture.md](docs/architecture.md).

## Download

From [Releases](https://github.com/armature-ai-labs/armature-studio/releases): the `.dmg` for a Mac with Apple chip,
`.msi` or `-setup.exe` for Windows, `.AppImage` or `.deb` for Linux. The Mac app is signed and notarised, so it
opens normally. Windows builds are not code-signed yet: choose More info, then Run anyway.

**Which version do I have?** It's at the bottom of the sidebar (`v0.3.0`), and Settings → About shows the details:
release, pre-release or development build, the commit and build date, and what's in this version. Studio checks
GitHub for a newer release when it starts (you can turn that off there) and shows a banner with what's new and a
Download button. Every change is listed in [CHANGELOG.md](CHANGELOG.md).

## Safety

- **Each device has its own stop** on its card and page: the E-STOP for a microDuck (while its Studio is open in
  the app) and Stop for an arm. A stopped SO-101 comes down slowly, then its torque goes off; a second stop on the
  way down cuts the power at once, and it drops.
- **Stop all** stops every connected device at once: Esc (unless a dialog is open), Cmd/Ctrl+. or Armature Studio ›
  Stop All Hardware, and a small "Stop all" in the top bar while two or more devices are connected. It stays on
  until you reset it, and nothing can move while it is on. With nothing connected there is nothing to stop, so it
  does nothing.
- Connecting never moves anything. Only a control that says it moves something does.
- Other computers on the network can watch Studio but never control it. Commands must come from Studio's own
  window, or carry the app's secret token.

## How it fits together

```
Armature Studio (Tauri app)
├── shell (Rust): windows, menus, stopping, version, Models ── armature-core (Rust)
│                                                            ├── models: Commutator's router (library)
│                                                            └── 3D: depth fusion, robot kinematics (from lerobot_3d)
├── main window ── http://127.0.0.1:<port>/ ── local service: device list, nicknames, stop-all latch, one log,
│                                              update check (Python today, moving to Rust)
└── one window per microDuck ── http://<duck>:8000/   (the duck's own Studio: setup, IMU, gamepad, chat)
```

- `app/`: the Tauri shell (Rust). Starts the local service, opens duck windows, stops one device or all of them,
  runs the Models page, keeps API keys in the system keychain.
- `core/`: the Rust core (`armature-core`, [its README](core/README.md)): model routing with Commutator, and the
  3D pipeline and robot kinematics ported from [lerobot_3d](https://github.com/SergioMOrozco/lerobot_3d), checked
  against lerobot_3d's own results. Real-time work (cameras, arm drivers, teleop) goes here.
- `service/`: the local service (`python -m armature_service`), bundled as a signed folder build.
- `ui/`: the app's screens (Preact + htm, no build step), served by the local service.
- The microDuck's Studio lives in [Armature-Duck-2.0](https://github.com/armature-ai-labs/Armature-Duck-2.0)
  (`software/studio`) and runs on the duck. It works in a browser too.

## Develop

```bash
# The service and the screens, in your browser (no Models page there: it needs the desktop app):
cd service && pip install -r requirements.txt && python -m armature_service --port 8770 --open

# The desktop app (starts the service from source):
cd app && npm ci --include=dev && npx tauri dev

# Tests
cd service && python -m unittest discover -s tests     # local service
cd core && cargo test --release                         # Rust core, with parity against lerobot_3d
cd app/src-tauri && cargo test                          # desktop shell
python3 scripts/version.py                              # the version agrees in every file
bash scripts/build_service.sh                           # folder build + smoke test

# Try model routing from the command line
cd core && cargo run --example route -- "pick up the red cup" so101
```

If `npm ci` installs nothing, your shell has `NODE_ENV=production`; `--include=dev` gets the Tauri CLI anyway.

On macOS, build the service with a standalone Python, not a framework one (python.org, Homebrew, setup-python):
the app bundle copies the service without its symlinks, and Apple rejects the copied framework files.
`uv venv --seed --python 3.12 --python-preference only-managed .venv && source .venv/bin/activate` does it;
`build_service.sh` stops with an error if the folder has symlinks.

## Releasing

Versions are semantic, `MAJOR.MINOR.PATCH`: a plain version (`0.3.0`) is published as a normal release and becomes
the latest; one with a suffix (`0.3.0-beta.1`) as a pre-release. The version lives in seven files, which
`scripts/version.py` keeps in step (CI fails if they differ):

1. While working, add each change under **Unreleased** in `CHANGELOG.md` (Added, Changed, Fixed).
2. To release, run `python3 scripts/version.py set 0.3.0`. It writes the version everywhere and turns Unreleased
   into `## [0.3.0] - <today>`. Commit and merge that.
3. Run **Actions → Release** with tag `v0.3.0` (or push the tag). The workflow checks the tag against every
   version file, uses that CHANGELOG section as the release notes, builds every platform, and stamps the release
   tag, commit and build date into the app (Settings → About).

`python3 scripts/version.py` shows the version in each file; `python3 scripts/version.py notes 0.3.0` prints the
notes a release will get.

The Mac build is signed with the team's Developer ID, notarised and stapled; the job
fails unless Apple answers "Accepted". It needs seven repository secrets, which you set yourself from a Mac with the
certificate in its keychain (each script asks with hidden input):

```bash
scripts/set-apple-secrets.sh "$HOME/Downloads/Armature Lab/.geas-signing"
scripts/set-apple-api-key.sh ~/Downloads/AuthKey_<KEYID>.p8
```

## Related projects

- [Armature-Duck-2.0](https://github.com/armature-ai-labs/Armature-Duck-2.0): the microDuck, and the Studio that
  runs on it.
- [Commutator](https://github.com/armature-ai-labs/geas/tree/main/commutator): Armature's open-source AI gateway for robots. Its
  own project; Studio uses its router as a library, pinned to a commit.
- [SO101-Studio](https://github.com/armature-ai-labs/SO101-Studio): the arm teleop app whose features move into
  Studio's arm pages.
- [lerobot_3d](https://github.com/SergioMOrozco/lerobot_3d) by Sergio Orozco: multi-camera 3D for LeRobot arms.
  Studio's 3D pipeline is ported from it.

## Licence

Apache-2.0 (`LICENSE`). Ported code, robot models, fonts and vendored libraries, with their licences:
[NOTICE.md](NOTICE.md).
