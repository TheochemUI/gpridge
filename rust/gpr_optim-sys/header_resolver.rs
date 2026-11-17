// SPDX-License-Identifier: MIT

use std::path::{Path, PathBuf};

const HEADER_SUFFIX: &str = "gpr/capi/gpr_optim_c.h";

/// Resolve the installed C header used to generate bindings.
///
/// `explicit` accepts either an include root containing
/// `gpr/capi/gpr_optim_c.h` or the full path to that header. When it is not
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
            "GPR_OPTIM_INCLUDE does not provide an installed gpr_optim header. \
             Expected {} or {}. The include root must contain gpr/capi/gpr_optim_c.h.",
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
            "pkg-config found gpr_optim without an installed include directory. \
             Set GPR_OPTIM_INCLUDE to the installed include root or the full \
             path to gpr/capi/gpr_optim_c.h."
                .to_owned(),
        )
    } else {
        let searched = pkg_config_include_paths
            .iter()
            .map(|path| path.join(HEADER_SUFFIX).display().to_string())
            .collect::<Vec<_>>()
            .join(", ");

        Err(format!(
            "pkg-config found gpr_optim, but no installed gpr_optim header was \
             found. Searched: {searched}. Set GPR_OPTIM_INCLUDE to the installed \
             include root or the full path to gpr/capi/gpr_optim_c.h."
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
