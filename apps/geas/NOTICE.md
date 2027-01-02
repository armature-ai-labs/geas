# Notices and licences

Armature Studio is maintained by Armature AI Labs and licensed under Apache-2.0 (`LICENSE`).

Earlier versions of this repository held a copy of the microDuck's web Studio, based on Microduck Studio from
[microduck-replica](https://github.com/fanhao375/microduck-replica). That Studio now lives in
[Armature-Duck-2.0](https://github.com/armature-ai-labs/Armature-Duck-2.0) (`software/studio`), with its notices.
The arm control in the coming builds is ported from [SO101-Studio](https://github.com/armature-ai-labs/SO101-Studio).

| Path | What | Licence |
|---|---|---|
| `ui/vendor/preact-htm.module.js` | Preact, htm | MIT, Apache-2.0 (`ui/vendor/licenses/`) |
| `ui/vendor/fonts/` | Space Grotesk, Space Mono, Instrument Serif | SIL Open Font License 1.1 (`ui/vendor/licenses/OFL-*.txt`) |
| `app/src-tauri/icons/`, `ui/icon.svg` | "Mirror pair" icon, from SO101-Studio | Apache-2.0 |
| `core/src/models.rs` | Uses the routing core of [Commutator](https://github.com/armature-ai-labs/geas/tree/main/commutator) (Armature AI Labs), itself a Rust port of [solo-router](https://github.com/ddiddi/solo-router) | Apache-2.0 (see Commutator's NOTICE) |
| `core/src/` (`rgbd`, `fuse`, `robot`, `so101`) | Ported from [lerobot_3d](https://github.com/SergioMOrozco/lerobot_3d) (Sergio Orozco) | MIT (`core/assets/LICENSE-lerobot_3d`) |
| `core/assets/so101/` | SO-101 URDF and meshes, from lerobot_3d | MIT (`core/assets/LICENSE-lerobot_3d`) |
| `core/assets/yam/` | I2RT YAM station URDF and meshes, from lerobot_3d (vendored from I2RT) | MIT (`core/assets/yam/LICENSE`) |
| `service/guides/microduck.json`, `ui/guideview.js` | The building guide, in our own words, and our own simple sketch of the duck. The parts, sizes and order of steps were learned from 机械行者Robo's build manual, CAD and videos for [microduck-replica](https://github.com/fanhao375/microduck-replica-cad) (CC BY-NC-SA 4.0), which are linked and not included. Microduck is a robot by [Pollen Robotics](https://pollen-robotics.com/microduck/) | Apache-2.0 |
| Rust libraries built into the app (release builds) | The packages in `service/Cargo.lock` and `app/src-tauri/Cargo.lock` (axum, tokio, tower-http, ureq, rustls, Tauri and theirs) | Each package's own licence, mostly MIT or Apache-2.0 (`cargo metadata` lists them) |
