// SPDX-License-Identifier: MIT

use std::path::{Path, PathBuf};

const HEADER_SUFFIX: &str = "gpr/capi/gpridge_c.h";

/// Resolve the installed C header used to generate bindings.
///
/// `explicit` accepts either an include root containing
/// `gpr/capi/gpridge_c.h` or the full path to that header. When it is not
/// set, the resolver searches the include roots reported by pkg-config.
pub fn resolve_header(
    pkg_config_include_paths: &[PathBuf],
    explicit: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        let candidate = header_at(path);
        if candidate.is_file() {
            return Ok(candidate);
        }

        return Err(format!(
            "GPRIDGE_INCLUDE does not provide an installed gpridge header. \
             Expected {} or {}. The include root must contain gpr/capi/gpridge_c.h.",
            path.display(),
            candidate.display()
        ));
    }

    for include_root in pkg_config_include_paths {
        let candidate = include_root.join(HEADER_SUFFIX);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    if pkg_config_include_paths.is_empty() {
        Err(
            "pkg-config found gpridge without an installed include directory. \
             Set GPRIDGE_INCLUDE to the installed include root or the full \
             path to gpr/capi/gpridge_c.h."
                .to_owned(),
        )
    } else {
        let searched = pkg_config_include_paths
            .iter()
            .map(|path| path.join(HEADER_SUFFIX).display().to_string())
            .collect::<Vec<_>>()
            .join(", ");

        Err(format!(
            "pkg-config found gpridge, but no installed gpridge header was \
             found. Searched: {searched}. Set GPRIDGE_INCLUDE to the installed \
             include root or the full path to gpr/capi/gpridge_c.h."
        ))
    }
}

fn header_at(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join(HEADER_SUFFIX)
    } else {
        path.to_path_buf()
    }
}
