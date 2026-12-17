//! Phase 1c check: GPU Newton constraint solver vs MuJoCo C.
//!
//!   solve_check [--model scene_walk.xml] [--variant raw|geas|both] [--check 1024] [--msl out.metal]

#[cfg(target_os = "macos")]
include!("../solve_impl.rs");

#[cfg(not(target_os = "macos"))]
fn main() {
    println!("SKIP: solve_check needs macOS (Metal)");
}
