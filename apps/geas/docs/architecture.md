# Armature Studio: architecture and plan

## Decisions (December 2026)

- **One desktop app** (Tauri), signed and notarised for macOS, with Windows and Linux builds. Icon: the Geas icon
  (the Armature mark, white on a dark tile), since 20 Dec 2026. This repo.
- **Rust for everything real-time:** cameras, the 3D pipeline, arm drivers (Feetech, Piper CAN), the teleop loop
  and stopping live in the Rust core (`core/`, `armature-core`). Python stays only as optional helpers, started when
  their feature is used: SAM2 masking, writing LeRobot datasets in LeRobot's exact format, ROS 2 for the YAM. The
  local service (device list, nicknames, stop latch, log, update check) is Rust too since 31 Dec 2026 and runs
  inside the app, so it ends when the app does, also when the app is forced to close.
- **microDuck:** its Studio program keeps running on the duck, decides what is allowed there and keeps working in a
  browser. Geas has its own screens for it (2 Jan 2027) and one connection per duck (`service/src/link.rs`): state, E-STOP,
  stand, walk, drive, walks. What they do not have yet opens in the duck's own window.
- **Arms:** several at once, also of the same type, one worker per device. Every arm gets a nickname, tied to its USB
  adapter's serial number, not its port. On arms Armature owns, the name is also stored on the arm; on anyone
  else's, the user chooses.
- **Screens:** Preact + htm, no build step, the Armature palette and fonts. Every device gets Get started, Calibrate,
  Control, Debug, Logs. Arm pages are ported from SO101 Studio to Preact.
- **Stopping:** each device has its own stop on its card and page (duck: E-STOP; arm: it comes down slowly, then torque off; a second stop cuts the power).
  Stop all (Esc, Cmd/Ctrl+., a quiet top-bar control shown with 2+ devices connected) stops every connected device
  at once and latches until reset. Nothing connected: nothing to stop, nothing latches.
- **3D, from [lerobot_3d](https://github.com/SergioMOrozco/lerobot_3d)** (MIT): ported to Rust and checked against
  lerobot_3d's own results. The app draws it in its own three.js view (not viser). Cameras: Intel RealSense,
  Orbbec, and ROS 2 cameras. Computers: Mac (Apple silicon), Linux PCs, Jetson / Linux ARM, Windows. Order: live 3D
  view, camera calibration, recording LeRobot datasets, YAM teleop.
- **Models, with [Commutator](https://github.com/armature-ai-labs/geas/tree/main/commutator):** since 20 Dec 2026 Commutator lives in the same repo as the app
  (`commutator/`, its own Cargo workspace), and the app uses its router crate by path. The app adds what only Studio knows: each hardware
  kind's robot type, Studio's stop state (stop on: every route goes to `safety-controller`), which providers have an
  API key (keys stay in the system keychain), and a per-user config. Connecting to a Commutator running on a robot
  or an edge box comes once Commutator runs there.
- **Chat:** the chat with gated computer use stays. Today: in each duck window (the duck's own chat). Next: the agent
  moves into the app, so the chat works without a duck and operates the app's own screens, with Approve before any
  move; its model calls go through Commutator once Commutator calls models.
- **Versions:** semantic. `X.Y.Z` is a normal release, `X.Y.Z-suffix` a pre-release. `scripts/version.py` keeps the
  version the same in every file; release notes come from `CHANGELOG.md`; builds carry their tag, commit and date
  (Settings → About); the app checks GitHub Releases for updates (can be turned off).
- **Accounts:** none needed. An optional Armature sign-in later, for lab fleet ownership, syncing nicknames and
  calibrations, and a shared AI key.

## Where it stands

- **Done:** the Tauri shell, the local service, stopping (per device and all), microDuck windows with their E-STOP,
  one log, versions and update check, signed and notarised macOS releases (v0.2.0), the Rust core's 3D pipeline and
  robot kinematics (no screen yet), and the Models page.

## Next, by area

- **Arms**
  1. SO-101: USB discovery by serial number, nicknames, calibration (from SO101 Studio's calibrator), joint control,
     leader → follower teleop with the 18° readiness check, soft start and the 1 s operator-loss stop; several pairs
     at once. Drivers in Rust.
  2. Piper + 7-DOF leader (CAN link fix-it, the 7-DOF joint map) and Hiwonder SO-101 (HX-30HM bus servos).
  3. Later: SO-102, I2RT YAM.
- **3D and data**
  1. Live 3D view: cameras fused into one cloud, the robot drawn from its joints, camera frustums and views.
  2. Camera calibration: capture, mask the robot, ICP onto its mesh, the table plane.
  3. Recording LeRobot datasets with depth, camera poses and per-link clouds, and trimming.
  4. YAM teleop: keyboard and drag-handle control with IK and the safety limits.
- **App**
  - Chat in the app; the duck's pages inside the main window; a debug bundle.
  - Models: connect to a remote Commutator; route the chat and the arm policies through it once it calls models.
  - Optional sign-in.

## Who may do what (the local service)

- Binds to 127.0.0.1 only (`--lan` lets other computers watch).
- Commands (anything but GET) only from this computer, and only from Studio's own page (same Origin) or with the
  app's secret token. The Host header must name the service (no DNS rebinding).
- Duck windows get one native command, stop all (`app/src-tauri/capabilities/duck.json`).
- The main window's native commands are listed in `app/src-tauri/capabilities/main.json`. The release page it opens
  and the API keys it saves are checked in Rust; a page never passes a URL, and keys never come back to a page.
