// SPDX-License-Identifier: MIT

#[path = "../header_resolver.rs"]
mod header_resolver;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_TEMP_DIR: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let number = NEXT_TEMP_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "gpr-optim-sys-header-resolver-{}-{number}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("create temporary directory");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write_header(&self) -> PathBuf {
        let header = self.path.join("gpr/capi/gpr_optim_c.h");
        fs::create_dir_all(header.parent().expect("header parent"))
            .expect("create header directory");
        fs::write(&header, "/* installed header */\n").expect("write header");
        header
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn resolves_header_from_pkg_config_include_root() {
    let include_root = TempDir::new();
    let expected = include_root.write_header();

    let actual =
        header_resolver::resolve_header(&[include_root.path().to_path_buf()], None)
            .expect("resolve pkg-config header");

    assert_eq!(actual, expected);
}

#[test]
fn resolves_header_from_explicit_include_root() {
    let include_root = TempDir::new();
    let expected = include_root.write_header();

    let actual = header_resolver::resolve_header(&[], Some(include_root.path()))
        .expect("resolve explicit include root");

    assert_eq!(actual, expected);
}

#[test]
fn resolves_header_from_explicit_header_path() {
    let include_root = TempDir::new();
    let expected = include_root.write_header();

    let actual = header_resolver::resolve_header(&[], Some(&expected))
        .expect("resolve explicit header path");

    assert_eq!(actual, expected);
}

#[test]
fn rejects_missing_explicit_header() {
    let missing = TempDir::new().path().join("missing");

    let error = header_resolver::resolve_header(&[], Some(&missing))
        .expect_err("missing explicit header must fail");

    assert!(error.contains("GPR_OPTIM_INCLUDE"));
    assert!(error.contains("gpr/capi/gpr_optim_c.h"));
}

#[test]
fn rejects_missing_pkg_config_header() {
    let include_root = TempDir::new();

    let error =
        header_resolver::resolve_header(&[include_root.path().to_path_buf()], None)
            .expect_err("missing pkg-config header must fail");

    assert!(error.contains("pkg-config found gpr_optim"));
    assert!(error.contains(&include_root.path().display().to_string()));
}

#[test]
fn rejects_absent_include_metadata() {
    let error = header_resolver::resolve_header(&[], None)
        .expect_err("missing include metadata must fail");

    assert!(error.contains("without an installed include directory"));
    assert!(error.contains("GPR_OPTIM_INCLUDE"));
}
