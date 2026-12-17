//! Phase 1a check and speed reading for the contact-free GPU physics step.
//!
//!   step_check [--model scene.xml] [--variant raw|geas|both] [--check 256] [--worlds 1024,4096,16384]
//!              [--nsub 4] [--msl out.metal]
//!
//! Exits 1 on FAIL; prints SKIP when there is no Metal device. `--worlds ""` skips the speed part.

#[cfg(target_os = "macos")]
include!("../step_impl.rs");

#[cfg(not(target_os = "macos"))]
fn main() {
    println!("SKIP: step_check needs macOS (Metal)");
}
