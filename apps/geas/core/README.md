# armature-core

The fast path of Armature Studio, in Rust: cameras, 3D and robots. The 3D parts are ported from
[lerobot_3d](https://github.com/SergioMOrozco/lerobot_3d) (MIT, Sergio Orozco).

| Module | What | lerobot_3d source |
|---|---|---|
| `rgbd` | Depth to points, transforms, color sampling, depth-to-color registration | `point_clouds/rgbd.py` |
| `fuse` | Aligned RGB-D cameras into one world-frame colored cloud; voxel downsampling | `get_fused_point_cloud` (Open3D) |
| `robot` | URDF forward kinematics, visual meshes, per-link point samples | `RobotState` (urchin, Open3D) |
| `so101` | LeRobot motor positions to SO-101 joint radians and back | `RobotState` calibration |
| `models` | Which AI model handles a robot request, where it runs and why | [Commutator](https://github.com/armature-ai-labs/geas/tree/main/commutator)'s router, as a library |

`models` uses Commutator (Armature's open-source AI gateway for robots) pinned to a commit in `Cargo.toml`. It adds
Studio's robot types, Studio's stop state (stop on: everything goes to `safety-controller`), which providers have an
API key, and a per-user config (`<data>/commutator/router.yaml`, falling back to the built-in one if broken). Try it:
`cargo run --example route -- "pick up the red cup" so101`. To move to a newer Commutator, change the `rev` in
`Cargo.toml` and `COMMUTATOR_REV` in `src/models.rs`, then run the tests.

`assets/` holds the SO-101 and I2RT YAM station URDFs and meshes (MIT, see the licence files there).

## Tests

```bash
cargo test --release                       # unit tests and parity with lerobot_3d
cargo run --release --example bench        # timing at real camera sizes
```

`tests/parity.rs` checks the Rust results against numbers from lerobot_3d's own code (`rgbd.py`, the Open3D calls
of its fusion, urchin forward kinematics). To regenerate them:

```bash
python -m venv venv && . venv/bin/activate && pip install numpy urchin open3d
python tests/gen_fixtures.py /path/to/lerobot_3d
```

## Speed

Same machine (2 cores), Rust (`--release`) against lerobot_3d's Python:

| Step | Rust | Python |
|---|---|---|
| Fuse 2 cameras, 848×480, every pixel (751,458 points) | 5.5 to 7 ms | 21.5 ms (Open3D) |
| Voxel downsample, 5 mm | 42 to 53 ms | 631 ms (Open3D) |
| Register depth to color, 640×480 | 6 to 9 ms | 38 ms (numpy) |
| SO-101 forward kinematics and posed link points | 0.03 ms | 0.21 ms (urchin, numpy) |
