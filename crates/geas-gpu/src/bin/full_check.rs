//! Phase 1c check: the full GPU physics step vs MuJoCo C mj_step, standing test and speed.
//!
//!   full_check [--model scene_walk.xml] [--variant raw|geas|both] [--check 1024] [--worlds 1024,4096,16384] [--nsub 4]

#[cfg(target_os = "macos")]
include!("../full_impl.rs");

#[cfg(not(target_os = "macos"))]
fn main() {
    println!("SKIP: full_check needs macOS (Metal)");
}
