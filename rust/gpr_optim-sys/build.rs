// Generate Rust FFI from the gpr_optim and rgpot engine C headers.
// With the `link` feature enabled (default), also link the installed libgpr_optim.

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
    if root.join("gpr/capi/gpr_optim_c.h").is_file() {
        Some(root)
    } else {
        None
    }
}

fn run_build() -> Result<(), String> {
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=GPR_OPTIM_LIBDIR");
    println!("cargo:rerun-if-env-changed=GPR_OPTIM_INCLUDE");
    println!("cargo:rerun-if-env-changed=LIBCLANG_PATH");

    let link_enabled = env::var_os("CARGO_FEATURE_LINK").is_some();
    let explicit_header = env::var_os("GPR_OPTIM_INCLUDE").map(PathBuf::from);

    let (header, libdir) = if link_enabled {
        let probed = pkg_config::Config::new()
            .atleast_version("0.6.0")
            .probe("gpr_optim");
        if let Ok(lib) = &probed {
            let header =
                header_resolver::resolve_header(&lib.include_paths, explicit_header.as_deref())?;
            let libdir = lib.link_paths.first().cloned();
            (header, libdir)
        } else if let (Ok(dir), Some(include)) =
            (env::var("GPR_OPTIM_LIBDIR"), explicit_header.as_deref())
        {
            println!("cargo:rustc-link-search=native={dir}");
            println!("cargo:rustc-link-lib=gpr_optim");
            let header = header_resolver::resolve_header(&[], Some(include))?;
            (header, Some(PathBuf::from(dir)))
        } else if env::var_os("GPR_OPTIM_LIBDIR").is_some() {
            return Err(
                "GPR_OPTIM_LIBDIR requires GPR_OPTIM_INCLUDE when pkg-config is unavailable. \
                 Set it to the installed include root or full path to gpr/capi/gpr_optim_c.h."
                    .to_string(),
            );
        } else if explicit_header.is_some() {
            return Err(
                "GPR_OPTIM_INCLUDE requires GPR_OPTIM_LIBDIR when pkg-config is unavailable."
                    .to_string(),
            );
        } else {
            return Err(
                "gpr_optim-sys needs the installed gpr_optim C library. Set PKG_CONFIG_PATH so \
                 `pkg-config gpr_optim` succeeds, or set GPR_OPTIM_LIBDIR and \
                 GPR_OPTIM_INCLUDE. This crate binds the installed C API with bindgen; \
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
        if let Ok(lib) = cfg.atleast_version("0.6.0").probe("gpr_optim") {
            let header = header_resolver::resolve_header(&lib.include_paths, None)?;
            (header, None)
        } else {
            return Err(
                "gpr_optim-sys (without `link`) needs the gpr_optim C header. \
                 Set GPR_OPTIM_INCLUDE or PKG_CONFIG_PATH."
                    .to_string(),
            );
        }
    };

    if !header.is_file() {
        return Err(format!(
            "gpr_optim C header not found at {}",
            header.display()
        ));
    }
    println!("cargo:rerun-if-changed={}", header.display());
    if let Some(dir) = &libdir {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    }

    ensure_libclang();
    let out_dir = env::var("OUT_DIR").map_err(|e| format!("OUT_DIR is not set: {e}"))?;
    let out = PathBuf::from(out_dir);
    let header_str = header.to_str().ok_or_else(|| {
        format!(
            "gpr_optim C header path is not valid UTF-8: {}",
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
        .map_err(|e| format!("bindgen failed on the gpr_optim C headers ({header_str}): {e}"))?;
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
            eprintln!("gpr_optim-sys build failed: {msg}");
            ExitCode::FAILURE
        }
    }
}
