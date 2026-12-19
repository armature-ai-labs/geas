//! Raw bindings to ggml 1.3.0 (submodule `ggml`, commit 1b7fc2e).
//!
//! The model code for `geas-vla` is written in Rust on top of these calls; ggml
//! does the maths on Metal, CUDA, Vulkan or the CPU.
#![allow(non_upper_case_globals, non_camel_case_types, non_snake_case, dead_code, clippy::all)]
include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
