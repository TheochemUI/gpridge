#!/usr/bin/env python3
"""Write gpr_optim.pc with its directories relative to the file itself.

pkg-config --define-prefix sets prefix to the directory two levels above the
pkgconfig/ directory of the file, and rewrites each variable whose text starts
with the old text of prefix. Below lib/<triplet>/pkgconfig that directory is
lib/, so a file that builds includedir and libdir from prefix sends both into
lib/.
Here includedir and libdir start from ${pcfiledir} instead. The ./ after
${pcfiledir} in includedir keeps its text from starting with the text of
prefix, so pkg-config does not rewrite it. prefix itself still names lib/
under --define-prefix on such a layout; no other variable uses it.

A libdir or includedir that Meson leaves absolute lies outside the prefix,
cannot move with it, and is written as it is.

--sanitize takes the value of b_sanitize. Unless it is none, Libs carries the
same -fsanitize= list, because a sanitized library needs the sanitizer
runtime in the program that loads it.

With --check-layouts, the script installs rendered files into scratch trees
for both libdir layouts and fails unless the pkg-config on $PKG_CONFIG, or
else on PATH, finds the header and the library with and without
--define-prefix.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath


def _relative_parts(name: str, value: str) -> tuple[str, ...]:
    parts = PurePosixPath(value).parts
    if not parts or ".." in parts:
        raise SystemExit(f"{name} {value!r} is not a directory below the prefix")
    return parts


def render(
    prefix: str,
    libdir: str,
    includedir: str,
    version: str,
    variables: list[str],
    sanitize: str = "none",
    requires: str = "",
    extra_libs: str = "",
    extra_cflags: str = "",
) -> str:
    # The file is installed in libdir/pkgconfig, so libdir is its parent.
    if PurePosixPath(libdir).is_absolute():
        top = prefix
    else:
        steps = len(_relative_parts("libdir", libdir)) + 1
        top = "${pcfiledir}/" + "/".join([".."] * steps)
    if PurePosixPath(includedir).is_absolute():
        include = includedir
    else:
        tail = "/".join(_relative_parts("includedir", includedir))
        if top.startswith("${pcfiledir}/"):
            include = "${pcfiledir}/./" + top.removeprefix("${pcfiledir}/")
        else:
            include = top
        include += "/" + tail
    libs = "-L${libdir} -lgpr_optim"
    if extra_libs:
        libs += " " + extra_libs.strip()
    if sanitize not in ("", "none"):
        libs += f" -fsanitize={sanitize}"
    lines = [f"prefix={top}", f"includedir={include}", "libdir=${pcfiledir}/..", ""]
    if variables:
        lines += [*variables, ""]
    lines += [
        "Name: gpr_optim",
        "Description: Gaussian process accelerated saddle searches (C API)",
        "URL: https://theochemui.github.io/gpridge/",
        f"Version: {version}",
    ]
    if requires:
        lines.append(f"Requires: {requires}")
    lines += [
        f"Libs: {libs}",
        "Cflags: "
        + " ".join(part for part in ("-I${includedir}", extra_cflags.strip()) if part),
    ]
    return "\n".join(lines) + "\n"


def _query(pkg_config: str, pc_dir: Path, args: list[str]) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PKG_CONFIG")}
    env["PKG_CONFIG_PATH"] = str(pc_dir)
    return subprocess.run(
        [pkg_config, *args, "gpr_optim"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


def _check_layout(pkg_config: str, libdir: str, includedir: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "usr" / "local"
        pc_dir = prefix / libdir / "pkgconfig"
        header_dir = prefix / includedir / "gpr" / "capi"
        pc_dir.mkdir(parents=True)
        header_dir.mkdir(parents=True)
        (header_dir / "gpr_optim_c.h").write_text("ok\n")
        (prefix / libdir / "libgpr_optim.so").write_text("ok\n")
        (pc_dir / "gpr_optim.pc").write_text(
            render("/usr/local", libdir, includedir, "0.0.0", [])
        )
        for mode in ([], ["--define-prefix"]):
            found_include = _query(pkg_config, pc_dir, [*mode, "--variable=includedir"])
            found_lib = _query(pkg_config, pc_dir, [*mode, "--variable=libdir"])
            label = " ".join([libdir, includedir, *mode])
            if not (Path(found_include) / "gpr" / "capi" / "gpr_optim_c.h").is_file():
                raise SystemExit(f"{label}: includedir {found_include} has no header")
            if not (Path(found_lib) / "libgpr_optim.so").is_file():
                raise SystemExit(f"{label}: libdir {found_lib} has no library")
            print(f"{label}: ok")


def check_layouts() -> None:
    pkg_config = os.environ.get("PKG_CONFIG") or shutil.which("pkg-config")
    if not pkg_config:
        raise SystemExit("pkg-config is not on PATH")
    for libdir, includedir in (
        ("lib", "include"),
        ("lib/x86_64-linux-gnu", "include"),
        ("lib/x86_64-linux-gnu", "include/gpridge"),
    ):
        _check_layout(pkg_config, libdir, includedir)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prefix")
    parser.add_argument("--libdir")
    parser.add_argument("--includedir")
    parser.add_argument("--version")
    parser.add_argument(
        "--variable",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="an extra pkg-config variable; repeat for more",
    )
    parser.add_argument("--sanitize", default="none", metavar="B_SANITIZE")
    parser.add_argument(
        "--requires",
        default="",
        help="pkg-config Requires field, for a public dependency such as minimage",
    )
    parser.add_argument(
        "--extra-libs",
        default="",
        help="extra libraries appended to Libs, for a dependency installed into this prefix",
    )
    parser.add_argument(
        "--extra-cflags",
        default="",
        help="extra flags appended to Cflags, such as the bundled Eigen include",
    )
    parser.add_argument("--output")
    parser.add_argument("--check-layouts", action="store_true")
    args = parser.parse_args()
    if args.check_layouts:
        check_layouts()
        return 0
    required = (args.prefix, args.libdir, args.includedir, args.version, args.output)
    if not all(required):
        parser.error(
            "--prefix, --libdir, --includedir, --version and --output are required"
        )
    for variable in args.variable:
        if "=" not in variable:
            parser.error(f"--variable {variable!r} is not NAME=VALUE")
    Path(args.output).write_text(
        render(
            args.prefix,
            args.libdir,
            args.includedir,
            args.version,
            args.variable,
            args.sanitize,
            args.requires,
            args.extra_libs,
            args.extra_cflags,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
