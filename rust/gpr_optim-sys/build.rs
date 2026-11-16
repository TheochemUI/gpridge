// Generate Rust FFI from the gpr_optim C header and link the installed library.
// The C++ core is not built here: a -sys crate binds the C API.

use std::env;
use std::path::PathBuf;

fn ensure_libclang() {
    if env::var_os("LIBCLANG_PATH").is_some() {
        return;
    }
    let mut hits = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/usr/lib") {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with("llvm-") && path.join("lib/libclang.so").is_file() {
                hits.push(path.join("lib"));
            }
        }
    }
    hits.sort();
    if let Some(dir) = hits.last() {
        env::set_var("LIBCLANG_PATH", dir);
    }
}

fn intree_header() -> PathBuf {
    PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../gpr/capi/gpr_optim_c.h")
}

fn main() {
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=GPR_OPTIM_LIBDIR");
    println!("cargo:rerun-if-env-changed=GPR_OPTIM_INCLUDE");
    println!("cargo:rerun-if-env-changed=LIBCLANG_PATH");

    let probed = pkg_config::Config::new()
        .atleast_version("0.6.0")
        .probe("gpr_optim");

    let (header, libdir) = if let Ok(lib) = &probed {
        let from_pkg = lib
            .include_paths
            .iter()
            .map(|dir| dir.join("gpr/capi/gpr_optim_c.h"))
            .find(|path| path.is_file());
        let header = from_pkg.unwrap_or_else(intree_header);
        let libdir = lib.link_paths.first().cloned();
        (header, libdir)
    } else if let Ok(dir) = env::var("GPR_OPTIM_LIBDIR") {
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib=gpr_optim");
        let header = env::var("GPR_OPTIM_INCLUDE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| intree_header());
        let header = if header.is_dir() {
            header.join("gpr/capi/gpr_optim_c.h")
        } else {
            header
        };
        (header, Some(PathBuf::from(dir)))
    } else {
        panic!(
            "gpr_optim-sys needs the installed gpr_optim C library. Set PKG_CONFIG_PATH so \
             `pkg-config gpr_optim` succeeds, or set GPR_OPTIM_LIBDIR to the directory that \
             contains libgpr_optim. This crate binds the C API with bindgen; it does not \
             build the C++ core."
        );
    };

    if !header.is_file() {
        panic!("gpr_optim C header not found at {}", header.display());
    }
    println!("cargo:rerun-if-changed={}", header.display());
    // libgpr_optim is a C++ shared library. Its DT_NEEDED entries pull in
    // libstdc++, so a C or Rust caller does not link that runtime itself.
    // Linking it here sends rustc's C driver looking for -lstdc++, which a
    // clang `cc` does not find on a Debian multiarch layout.
    if let Some(dir) = &libdir {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    }

    ensure_libclang();
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let bindings = bindgen::Builder::default()
        .header(header.to_str().expect("header path is utf-8"))
        .clang_arg("-std=c99")
        .allowlist_function("gpr_.*")
        .allowlist_function("GPR_.*")
        .allowlist_type("gpr_.*")
        .allowlist_var("GPR_.*")
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("bindgen failed on the gpr_optim C header");
    bindings
        .write_to_file(out.join("bindings.rs"))
        .expect("write bindings.rs");
}
