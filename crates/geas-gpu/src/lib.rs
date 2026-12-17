//! Geas Apple GPU physics (phase 0): MuJoCo-compatible kinematics and mass matrix as a Metal
//! kernel generated per model, one SIMD group of 32 lanes per world. MuJoCo C is the reference.

pub mod coll;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod model;
pub mod msl;
pub mod msl_cons;
pub mod msl_mm;
#[cfg(target_os = "macos")]
pub mod stepper;
