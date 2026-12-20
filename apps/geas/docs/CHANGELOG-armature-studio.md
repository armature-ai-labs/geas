# Armature Studio changelog (history)

Armature Studio's own versions, up to 0.3.0, before it moved into Geas as apps/geas on 20 Dec 2026. Since then the
app follows Geas's version and its changes are in the repo's CHANGELOG.md.

What changed in each version of Armature Studio. Versions are semantic (MAJOR.MINOR.PATCH): a plain version is a
normal release, and one with a suffix, like `0.3.0-beta.1`, is a pre-release. The app shows the section for the
version you have in Settings → About, and the Release workflow uses it as the release notes.

To release: add your changes under Unreleased, run `python3 scripts/version.py set X.Y.Z`, merge, then run the
Release workflow with tag `vX.Y.Z` (see README).

## [Unreleased]

## [0.3.0] - 2026-12-19

### Added
- The version is shown at the bottom of the sidebar and in Settings → About, with the build's commit and date and
  whether it is a release, a pre-release or a development build.
- Update check: Armature Studio looks for a newer release on GitHub when it starts (you can turn this off in
  Settings) and shows what's new, with a link to download it.
- Each microDuck's Studio version is shown on its card and page.
- Models page (desktop app): which AI model would handle a robot's request, where it runs (on the robot, an edge
  box, the cloud or the browser), the expected latency, the fallback chain and why each other model was ruled out.
  Routing by Commutator, Armature's open-source AI gateway for robots, built in as a library. While Stop is on,
  every request goes to the safety controller. Cloud API keys are kept in the system keychain. Your own routing
  config can be created, edited and checked from the page.

## [0.2.0] - 2026-12-18

### Added
- One desktop app for the microDuck and the arms: Home, Add hardware (with a read-only check of the duck), a page
  for each duck that opens its own Studio, Logs & debug, and Settings.
- Stopping: an E-STOP for each duck whose Studio is open in the app; a small Stop all once two or more devices are
  connected; Esc and Cmd/Ctrl+. stop everything.
- The Mac app is signed with Armature's Developer ID and notarised by Apple. Windows and Linux installers.

### Fixed
- The window could stay blank when the app was opened in the background.
- The Mac build is notarised again: its service is built with a standalone Python.
