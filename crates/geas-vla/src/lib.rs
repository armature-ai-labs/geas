//! Robot models (vision-language-action) written in Rust on ggml.
//!
//! The model code follows Tether's QVAC `vla-ggml` (Apache-2.0), which ports these models to ggml
//! in C++; each model here is checked layer by layer against its PyTorch reference.
pub mod ggml;
pub mod gguf;
pub mod pi05;
pub mod safetensors;
