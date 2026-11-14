#!/usr/bin/env python3
"""Put the wheel's Meson wraps on disk so an sdist builds without the network.

``python -m build --sdist`` configures with the setup args in
``pyproject.toml`` and then runs ``meson dist --include-subprojects``.
That archive contains only the subprojects the configure step actually
used. A wrap-git checkout is a git worktree, and ``meson dist`` packs a
git worktree with ``git archive``, which drops uncommitted patch files
and anything ``cargo vendor`` added. After the wraps are downloaded and
the crates are vendored, this script deletes every ``.git`` under
``subprojects/`` so the dist copies the patched tree and the vendor
directory instead.

Run this from the repository root before ``python -m build --sdist``.
The download needs a network. The sdist it prepares does not.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "wheel-vendor"

# Wraps the wheel configure reaches with the setup args in pyproject.toml.
# Nested wraps inside these trees are downloaded too. Wraps the wheel
# never configures (gtest, chemfiles, ira, mimalloc, ...) stay as wrap
# files and are not part of the sdist.
WHEEL_WRAPS = (
    "anneal",
    "core-math",
    "eigen",
    "linkcell",
    "minimage",
    "nanobind",
    "readcon-core",
    "readcon-db",
    "rgmin",
    "rgpot",
    "rgsaddle-headers",
)

VENDOR_CONFIG = """
[source.crates-io]
replace-with = "vendored-sources"

[source.vendored-sources]
directory = "vendor"
"""


def cargo_env() -> dict[str, str]:
    env = os.environ.copy()
    prefixes = [
        "/usr/local/cargo/bin",
        str(Path.home() / ".cargo" / "bin"),
    ]
    env["PATH"] = os.pathsep.join([*prefixes, env.get("PATH", "")])
    env.pop("CARGO_NET_OFFLINE", None)
    env.setdefault("LIBCLANG_PATH", "/usr/lib/llvm-18/lib")
    # This image's `c++` is clang without a libstdc++ link. The wheel
    # configure uses the same gcc the manylinux image uses.
    env.setdefault("CC", "gcc")
    env.setdefault("CXX", "g++")
    env.setdefault("FC", "gfortran")
    # readcon-core and rgmin require rustc 1.88. The image may default older.
    env.setdefault("RUSTUP_TOOLCHAIN", "1.88.0")
    return env


def run(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def download_wraps() -> None:
    # Only the top-level wraps. ``meson setup`` below fetches a nested wrap
    # when the wheel configure actually uses it. Downloading every wrap in
    # rgpot pulls optional crates the wheel never compiles, and those
    # checkouts would be packed with rgpot into the sdist.
    run(
        ["meson", "subprojects", "download", "-j", "4", *WHEEL_WRAPS],
        cwd=ROOT,
        env=cargo_env(),
    )


def setup_wheel_build() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    setup_args = list(pyproject["tool"]["meson-python"]["args"]["setup"])
    BUILD.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["meson", "setup", str(BUILD), *setup_args]
    if (BUILD / "meson-info").is_dir():
        cmd.append("--reconfigure")
    run(cmd, cwd=ROOT, env=cargo_env())


def cargo_roots() -> list[Path]:
    """Lockfiles of the Meson projects the wheel compiles.

    A wrap checkout also contains papers and benches with their own
    lockfiles. Those programs are not part of the wheel, and vendoring
    them pulls crates the sdist would then have to carry.
    """
    roots: list[Path] = []
    base = ROOT / "subprojects"
    if not base.is_dir():
        return roots
    for lock in base.rglob("Cargo.lock"):
        if any(part in {"vendor", "target", "packagecache"} for part in lock.parts):
            continue
        crate = lock.parent
        # The wheel's cargo custom targets. rgpot's Rust cores and the
        # papers and fuzz targets inside a wrap are not compiled.
        if crate.name not in {
            "rgmin",
            "anneal",
            "linkcell",
            "minimage",
        } and not crate.name.startswith(("readcon-core", "readcon-db")):
            continue
        if (crate / "meson.build").is_file():
            roots.append(crate)
    return roots


def drop_unused_vendors(keep: set[Path]) -> None:
    base = ROOT / "subprojects"
    if not base.is_dir():
        return
    for vendor in list(base.rglob("vendor")):
        if not vendor.is_dir() or vendor.name != "vendor":
            continue
        if any(part == "vendor" for part in vendor.relative_to(base).parts[:-1]):
            continue
        if vendor.resolve() in keep:
            continue
        print(f"removing unused {vendor.relative_to(ROOT)}", flush=True)
        shutil.rmtree(vendor)
        config = vendor.parent / ".cargo" / "config.toml"
        if config.is_file() and "vendored-sources" in config.read_text(encoding="utf-8"):
            text = config.read_text(encoding="utf-8")
            if text.strip() == VENDOR_CONFIG.strip():
                config.unlink()


def _vendor_config(existing: str, snippet: str) -> str:
    """Keep non-source settings and install cargo's source replacements."""
    kept: list[str] = []
    skipping = False
    for line in existing.splitlines(True):
        if line.startswith("[source.") or line.startswith("[source "):
            skipping = True
            continue
        if skipping and line.startswith("["):
            skipping = False
        if not skipping:
            kept.append(line)
    body = "".join(kept).strip()
    if body:
        body += "\n"
    return body + snippet.strip() + "\n"


def vendor_crates() -> int:
    env = cargo_env()
    count = 0
    for crate in cargo_roots():
        vendor = crate / "vendor"
        # Leave an existing vendor directory in place. anneal's nng and
        # metatensor-sys crates are path dependencies that live there;
        # deleting the directory makes `cargo vendor` unable to load them.
        # `cargo vendor` adds the registry and git crates beside those paths.
        print("+", "cargo", "vendor", "--locked", str(crate.relative_to(ROOT)), flush=True)
        proc = subprocess.run(
            ["cargo", "vendor", "--locked", "--versioned-dirs", str(vendor)],
            cwd=crate,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        snippet = proc.stdout
        start = snippet.find("[source.")
        if start < 0:
            raise SystemExit(f"cargo vendor printed no source config for {crate}")
        snippet = snippet[start:]
        for path in (str(vendor.resolve()), str(vendor)):
            snippet = snippet.replace(path, "vendor")
        cargo_dir = crate / ".cargo"
        cargo_dir.mkdir(exist_ok=True)
        config = cargo_dir / "config.toml"
        existing = config.read_text(encoding="utf-8") if config.is_file() else ""
        config.write_text(_vendor_config(existing, snippet), encoding="utf-8")
        count += 1
        print(f"vendored {crate.relative_to(ROOT)}", flush=True)
    return count


def warn_unlocked() -> None:
    base = ROOT / "subprojects"
    if not base.is_dir():
        return
    for manifest in base.rglob("Cargo.toml"):
        if any(part in {"vendor", "target", "packagecache"} for part in manifest.parts):
            continue
        if (manifest.parent / "Cargo.lock").is_file():
            continue
        if any((parent / "Cargo.lock").is_file() for parent in manifest.parents):
            continue
        print(f"warning: no Cargo.lock for {manifest.relative_to(ROOT)}", flush=True)


def strip_vcs_and_build_trees() -> None:
    base = ROOT / "subprojects"
    if not base.is_dir():
        return
    for git in list(base.rglob(".git")):
        if git.is_dir():
            shutil.rmtree(git)
        elif git.is_file():
            git.unlink()
    for target in list(base.rglob("target")):
        if not target.is_dir():
            continue
        if (target / "CACHEDIR.TAG").is_file() or (target / ".rustc_info.json").is_file():
            shutil.rmtree(target)


def main() -> int:
    os.chdir(ROOT)
    download_wraps()
    setup_wheel_build()
    # A configure can pull a wrap that was not on disk yet.
    download_wraps()
    warn_unlocked()
    count = vendor_crates()
    drop_unused_vendors({(crate / "vendor").resolve() for crate in cargo_roots()})
    strip_vcs_and_build_trees()
    if count == 0:
        print("no Cargo.lock files under subprojects/", file=sys.stderr)
        return 1
    print(f"prepared {count} cargo trees for an offline sdist")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
