//! Builds the C++ library with CMake and links it statically; needs CMake 3.20 and a C++20
//! compiler, no crates.
//!
//! - `HNSW_LITE_SOURCE_DIR`: the library's sources (by default, the repository this crate is in).
//! - `HNSW_LITE_C_LIB_DIR`: links the shared library `hnsw_lite_c` found there instead, and builds nothing.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs, thread};

fn run(command: &mut Command) {
    let status = command.status().unwrap_or_else(|e| panic!("cannot run {command:?}: {e} (is CMake installed?)"));
    assert!(status.success(), "{command:?} failed");
}

/// Cargo runs this again when one of the sources changes.
fn watch(dir: &Path) {
    println!("cargo:rerun-if-changed={}", dir.display());
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        println!("cargo:rerun-if-changed={}", entry.path().display());
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=HNSW_LITE_SOURCE_DIR");
    println!("cargo:rerun-if-env-changed=HNSW_LITE_C_LIB_DIR");
    if let Ok(dir) = env::var("HNSW_LITE_C_LIB_DIR") {
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib=dylib=hnsw_lite_c");
        return;
    }
    let source = env::var("HNSW_LITE_SOURCE_DIR").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../.."));
    assert!(source.join("include/hnsw_lite_c.h").exists(), "hnsw-lite's sources are not in {}: set HNSW_LITE_SOURCE_DIR to a checkout of https://github.com/praknig/hnsw_lite", source.display());
    watch(&source.join("src"));
    watch(&source.join("include"));
    println!("cargo:rerun-if-changed={}", source.join("CMakeLists.txt").display());

    let build = PathBuf::from(env::var("OUT_DIR").unwrap()).join("cmake");
    let lib = build.join("out");
    let mut configure = Command::new("cmake");
    // Always optimized: an unoptimized one is many times slower, and is not what is being debugged.
    configure.arg("-S").arg(&source).arg("-B").arg(&build).arg("-DCMAKE_BUILD_TYPE=Release").arg("-DCMAKE_POSITION_INDEPENDENT_CODE=ON");
    for part in ["TESTS", "BENCHMARKS", "EXAMPLES", "TOOLS", "PYTHON", "C"] {
        configure.arg(format!("-DHNSW_LITE_BUILD_{part}=OFF"));
    }
    for config in ["", "_RELEASE"] {
        configure.arg(format!("-DCMAKE_ARCHIVE_OUTPUT_DIRECTORY{config}={}", lib.display()));
    }
    run(&mut configure);
    let jobs = env::var("NUM_JOBS").ok().or_else(|| thread::available_parallelism().ok().map(|n| n.to_string())).unwrap_or_else(|| "2".into());
    run(Command::new("cmake").arg("--build").arg(&build).args(["--config", "Release", "--target", "hnsw_lite", "--parallel", &jobs]));

    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=hnsw_lite");
    let (os, abi) = (env::var("CARGO_CFG_TARGET_OS").unwrap(), env::var("CARGO_CFG_TARGET_ENV").unwrap());
    match os.as_str() {
        "macos" | "ios" | "freebsd" | "openbsd" => println!("cargo:rustc-link-lib=dylib=c++"),
        "windows" if abi == "msvc" => {} // the compiler's own object files name their runtime
        _ => println!("cargo:rustc-link-lib=dylib=stdc++"),
    }
}
