// Generate Rust FFI from the gpridge and rgpot engine C headers.
// With the `link` feature enabled (default), also link the installed libgpridge.

#[path = "header_resolver.rs"]
mod header_resolver;

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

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

fn in_tree_include_root() -> Option<PathBuf> {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR")?);
    let root = manifest.join("../..");
    if root.join("gpr/capi/gpridge_c.h").is_file() {
        Some(root)
    } else {
        None
    }
}

fn run_build() -> Result<(), String> {
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=GPRIDGE_LIBDIR");
    println!("cargo:rerun-if-env-changed=GPRIDGE_INCLUDE");
    println!("cargo:rerun-if-env-changed=LIBCLANG_PATH");

    let link_enabled = env::var_os("CARGO_FEATURE_LINK").is_some();
    let explicit_header = env::var_os("GPRIDGE_INCLUDE").map(PathBuf::from);

    let (header, libdir) = if link_enabled {
        let probed = pkg_config::Config::new()
            .atleast_version(env!("CARGO_PKG_VERSION"))
            .probe("gpridge");
        if let Ok(lib) = &probed {
            let header =
                header_resolver::resolve_header(&lib.include_paths, explicit_header.as_deref())?;
            let libdir = lib.link_paths.first().cloned();
            (header, libdir)
        } else if let (Ok(dir), Some(include)) =
            (env::var("GPRIDGE_LIBDIR"), explicit_header.as_deref())
        {
            println!("cargo:rustc-link-search=native={dir}");
            println!("cargo:rustc-link-lib=gpridge");
            let header = header_resolver::resolve_header(&[], Some(include))?;
            (header, Some(PathBuf::from(dir)))
        } else if env::var_os("GPRIDGE_LIBDIR").is_some() {
            return Err(
                "GPRIDGE_LIBDIR requires GPRIDGE_INCLUDE when pkg-config is unavailable. \
                 Set it to the installed include root or full path to gpr/capi/gpridge_c.h."
                    .to_string(),
            );
        } else if explicit_header.is_some() {
            return Err(
                "GPRIDGE_INCLUDE requires GPRIDGE_LIBDIR when pkg-config is unavailable."
                    .to_string(),
            );
        } else {
            return Err(
                "gpridge-sys needs the installed gpridge C library. Set PKG_CONFIG_PATH so \
                 `pkg-config gpridge` succeeds, or set GPRIDGE_LIBDIR and \
                 GPRIDGE_INCLUDE. This crate binds the installed C API with bindgen; \
                 it does not build the C++ core."
                    .to_string(),
            );
        }
    } else if let Some(include) = explicit_header.as_deref() {
        let header = header_resolver::resolve_header(&[], Some(include))?;
        (header, None)
    } else if let Some(root) = in_tree_include_root() {
        let header = header_resolver::resolve_header(&[], Some(&root))?;
        (header, None)
    } else {
        let mut cfg = pkg_config::Config::new();
        cfg.cargo_metadata(false);
        if let Ok(lib) = cfg
            .atleast_version(env!("CARGO_PKG_VERSION"))
            .probe("gpridge")
        {
            let header = header_resolver::resolve_header(&lib.include_paths, None)?;
            (header, None)
        } else {
            return Err(
                "gpridge-sys (without `link`) needs the gpridge C header. \
                 Set GPRIDGE_INCLUDE or PKG_CONFIG_PATH."
                    .to_string(),
            );
        }
    };

    if !header.is_file() {
        return Err(format!(
            "gpridge C header not found at {}",
            header.display()
        ));
    }
    println!("cargo:rerun-if-changed={}", header.display());
    if let Some(dir) = &libdir {
        let text = dir.to_string_lossy();
        // A comma or quote splits -Wl, and whitespace splits the link line.
        let unsafe_rpath = text.contains(',')
            || text.contains('\'')
            || text.chars().any(|item| item.is_whitespace());
        if unsafe_rpath {
            println!(
                "cargo:warning=skipping gpridge rpath; libdir contains whitespace, a comma, or a quote"
            );
        } else {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{text}");
        }
    }

    ensure_libclang();
    let out_dir = env::var("OUT_DIR").map_err(|e| format!("OUT_DIR is not set: {e}"))?;
    let out = PathBuf::from(out_dir);
    let header_str = header.to_str().ok_or_else(|| {
        format!(
            "gpridge C header path is not valid UTF-8: {}",
            header.display()
        )
    })?;
    let mut builder = bindgen::Builder::default()
        .header(header_str)
        .clang_arg("-std=c99")
        .allowlist_function("gpr_.*")
        .allowlist_function("GPR_.*")
        .allowlist_type("gpr_.*")
        .allowlist_var("GPR_.*")
        .allowlist_function("rgpot_engine_.*")
        .allowlist_type("RgpotEngine.*")
        .allowlist_type("rgpot_engine_.*")
        .allowlist_var("RGPOT_.*");

    let engine_header = header
        .parent()
        .and_then(|p| p.parent())
        .map(|gpr_dir| gpr_dir.join("potentials/rgpot_engine_c_abi.h"));
    if let Some(eh) = engine_header.filter(|p| p.is_file()) {
        if let Some(include_root) = eh.ancestors().nth(3) {
            for include_dir in [
                include_root.to_path_buf(),
                include_root.join("subprojects/rgpot/CppCore"),
            ] {
                if include_dir.join("rgpot/engine_c_abi.h").is_file() {
                    builder = builder.clang_arg(format!("-I{}", include_dir.display()));
                }
            }
        }
        println!("cargo:rerun-if-changed={}", eh.display());
        let eh_str = eh.to_str().ok_or_else(|| {
            format!(
                "rgpot_engine_c_abi.h path is not valid UTF-8: {}",
                eh.display()
            )
        })?;
        builder = builder.header(eh_str);
        let curvature = eh.with_file_name("gpr_engine_curvature.h");
        if curvature.is_file() {
            println!("cargo:rerun-if-changed={}", curvature.display());
            let curvature_str = curvature.to_str().ok_or_else(|| {
                format!(
                    "gpr_engine_curvature.h path is not valid UTF-8: {}",
                    curvature.display()
                )
            })?;
            builder = builder.header(curvature_str);
        }
    }

    let bindings = builder
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .map_err(|e| format!("bindgen failed on the gpridge C headers ({header_str}): {e}"))?;
    let bindings_path = out.join("bindings.rs");
    bindings
        .write_to_file(&bindings_path)
        .map_err(|e| format!("failed to write {}: {e}", bindings_path.display()))?;
    Ok(())
}

fn main() -> ExitCode {
    match run_build() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("gpridge-sys build failed: {msg}");
            ExitCode::FAILURE
        }
    }
}
