//! Phase 1b check: collisions and constraint rows on the GPU vs MuJoCo C.
//!
//!   cons_check [--model scene_walk.xml] [--variant raw|geas|both] [--check 1024] [--msl out.metal]

#[cfg(target_os = "macos")]
include!("../cons_impl.rs");

#[cfg(not(target_os = "macos"))]
fn main() {
    println!("SKIP: cons_check needs macOS (Metal)");
}
