//! Armature Studio core: the fast path for cameras, 3D and robots.
//!
//! The 3D parts are ported from lerobot_3d (github.com/SergioMOrozco/lerobot_3d, MIT, Sergio Orozco):
//! - [`rgbd`]: depth to points, transforms, color sampling, depth-to-color registration
//! - [`fuse`]: several aligned RGB-D cameras into one world-frame colored cloud, voxel downsampling
//! - [`robot`]: URDF forward kinematics, visual meshes and per-link point samples
//! - [`so101`]: LeRobot motor positions to SO-101 joint radians and back
//!
//! [`models`] picks the AI model for a robot request with the router of Commutator (Armature's AI gateway for robots).

pub mod arm_calibration;
pub mod feetech;
pub mod fuse;
pub mod models;
pub mod rgbd;
pub mod robot;
pub mod so101;

/// The bundled robot descriptions (URDFs and STL meshes), next to this crate.
pub fn assets_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets")
}
