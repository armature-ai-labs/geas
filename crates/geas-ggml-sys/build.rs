//! Builds the pinned ggml submodule as static libraries and generates bindings.
use std::{env, path::PathBuf};

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let src = root.join("ggml");
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let on = |b: bool| if b { "ON" } else { "OFF" };
    let cuda = env::var("CARGO_FEATURE_CUDA").is_ok();
    let vulkan = env::var("CARGO_FEATURE_VULKAN").is_ok();
    // GGML_NATIVE tunes for this CPU; release builds set GEAS_GGML_NATIVE=0.
    let native = env::var("GEAS_GGML_NATIVE").map(|v| v != "0").unwrap_or(true);

    let mut cfg = cmake::Config::new(&src);
    cfg.define("BUILD_SHARED_LIBS", "OFF")
        .define("GGML_BUILD_TESTS", "OFF")
        .define("GGML_BUILD_EXAMPLES", "OFF")
        .define("GGML_BACKEND_DL", "OFF")
        .define("GGML_NATIVE", on(native))
        .define("GGML_CUDA", on(cuda))
        .define("GGML_VULKAN", on(vulkan))
        .profile("Release");
    if target_os == "macos" {
        cfg.define("GGML_METAL", "ON").define("GGML_METAL_EMBED_LIBRARY", "ON").define("GGML_BLAS", "ON");
    }
    let dst = cfg.build();

    for dir in ["lib", "lib64"] {
        println!("cargo:rustc-link-search=native={}", dst.join(dir).display());
    }
    let mut libs = vec!["ggml", "ggml-base", "ggml-cpu"];
    if target_os == "macos" { libs.extend(["ggml-metal", "ggml-blas"]); }
    if cuda { libs.push("ggml-cuda"); }
    if vulkan { libs.push("ggml-vulkan"); }
    for l in &libs { println!("cargo:rustc-link-lib=static={l}"); }
    if target_os == "macos" {
        for f in ["Foundation", "Metal", "MetalKit", "Accelerate"] { println!("cargo:rustc-link-lib=framework={f}"); }
        println!("cargo:rustc-link-lib=c++");
    } else {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=gomp");
        if cuda { for l in ["cudart", "cublas", "cublasLt", "cuda"] { println!("cargo:rustc-link-lib={l}"); } }
        if vulkan { println!("cargo:rustc-link-lib=vulkan"); }
    }

    let bindings = bindgen::Builder::default()
        .header(root.join("wrapper.h").to_string_lossy())
        .clang_arg(format!("-I{}", src.join("include").display()))
        .allowlist_function("(ggml|gguf)_.*")
        .allowlist_type("(ggml|gguf)_.*")
        .allowlist_var("(GGML|GGUF)_.*")
        .prepend_enum_name(false)
        .layout_tests(false)
        .generate()
        .expect("bindgen failed");
    bindings.write_to_file(PathBuf::from(env::var("OUT_DIR").unwrap()).join("bindings.rs")).unwrap();
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-changed=ggml/include");
    println!("cargo:rerun-if-env-changed=GEAS_GGML_NATIVE");
}
