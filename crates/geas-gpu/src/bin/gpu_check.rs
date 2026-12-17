//! Phase 0 check and speed reading for the Apple GPU kinematics + mass-matrix kernel.
//!
//!   gpu_check [--model scene.xml] [--worlds 1024,4096,16384] [--check 512] [--reps 4] [--msl out.metal]
//!
//! L0 conformance against MuJoCo C (float64) on random poses, then GPU vs CPU speed.
//! `--worlds ""` skips the speed part. Exits 1 on FAIL; prints SKIP when there is no Metal device.

#[cfg(target_os = "macos")]
include!("../check_impl.rs");

#[cfg(not(target_os = "macos"))]
fn main() {
    println!("SKIP: gpu_check needs macOS (Metal)");
}
