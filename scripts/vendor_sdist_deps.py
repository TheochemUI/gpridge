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

import json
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


# Features the wheel's Meson custom targets pass to cargo. An empty
# string means the crate's default features.
CRATE_FEATURES = {
    "anneal": "capi",
    "linkcell": "capi",
    "minimage": "capi",
}
WHEEL_PLATFORMS = (
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "x86_64-apple-darwin",
    "aarch64-apple-darwin",
)
# Top-level trees the compiler never reads. Vendor crates are pruned
# separately, from the cargo resolve.
# rgpot registers test('c_symbols') outside with_tests, and files()
# requires docs/check_c_symbols.py at configure time. The directory is
# a handful of notes, not the xckernel fixtures under CppCore/tests.
KEEP_PREFIXES = (
    Path("rgpot/docs"),
)
JUNK_DIRS = {
    "docs",
    "doc",
    "paper",
    "papers",
    "bench",
    "benches",
    "benchmarks",
    "tests",
    "examples",
    "fuzz",
    "experiments",
    "proofs",
    "ci",
    ".github",
    "branding",
    "results",
    "pytest",
}


def _wrap_directory_and_revision(wrap: Path) -> tuple[str, str | None]:
    directory = wrap.stem
    revision = None
    for line in wrap.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("directory") and "=" in stripped:
            directory = stripped.split("=", 1)[1].strip()
        elif stripped.startswith("revision") and "=" in stripped:
            revision = stripped.split("=", 1)[1].strip()
    return directory, revision


def refresh_stale_wraps() -> None:
    """Drop a checkout whose wrap revision changed, and old readcon trees.

    Meson treats an existing directory as final, so a revised wrap-git
    pin would otherwise keep the previous checkout.
    """
    sub = ROOT / "subprojects"
    current: set[str] = set()
    for wrap in sub.glob("*.wrap"):
        text = wrap.read_text(encoding="utf-8")
        if "[wrap-redirect]" in text:
            continue
        directory, revision = _wrap_directory_and_revision(wrap)
        current.add(directory)
        dest = sub / directory
        if revision is None or not dest.is_dir():
            continue
        stamp = dest / ".gpridge-wrap-revision"
        recorded = stamp.read_text(encoding="utf-8").strip() if stamp.is_file() else ""
        if recorded != revision:
            print(f"refresh {directory} ({recorded or 'unrecorded'} -> {revision})", flush=True)
            shutil.rmtree(dest)
    for child in list(sub.iterdir()):
        if not child.is_dir():
            continue
        if child.name in {"packagefiles", "packagecache"}:
            continue
        if child.name.startswith(("readcon-core-", "readcon-db-")) and child.name not in current:
            print(f"removing stale {child.name}", flush=True)
            shutil.rmtree(child)


def stamp_wrap_revisions() -> None:
    sub = ROOT / "subprojects"
    for wrap in sub.glob("*.wrap"):
        text = wrap.read_text(encoding="utf-8")
        if "[wrap-redirect]" in text:
            continue
        directory, revision = _wrap_directory_and_revision(wrap)
        if revision is None:
            continue
        dest = sub / directory
        if dest.is_dir():
            (dest / ".gpridge-wrap-revision").write_text(revision + "\n", encoding="utf-8")


def _rm(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def prune_core_math() -> None:
    """Keep the three functions the library compiles, not the test corpora."""
    base = ROOT / "subprojects" / "core-math"
    src = base / "src"
    if not src.is_dir():
        return
    keep = {
        src / "binary64" / "exp",
        src / "binary64" / "log",
        src / "binary64" / "lgamma",
    }
    for child in list(src.iterdir()):
        if child.name != "binary64":
            _rm(child)
    binary64 = src / "binary64"
    if binary64.is_dir():
        for child in list(binary64.iterdir()):
            if child.name not in {"exp", "log", "lgamma"}:
                _rm(child)
    for path in list(src.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix == ".wc" or path.name.endswith("_mpfr.c") or path.name.startswith("check_"):
            path.unlink()
    print("pruned core-math to exp, log and lgamma", flush=True)


def prune_unneeded_trees() -> None:
    """Drop docs, benchmarks and tests from the wraps the sdist will carry.

    Junk sits under nested trees too (``rgpot/CppCore/tests`` holds the
    xckernel fixtures). A name match anywhere under ``subprojects/`` is
    enough: the wheel configure turns tests and examples off, and cargo
    does not compile a crate's tests or benches.
    """
    sub = ROOT / "subprojects"
    if not sub.is_dir():
        return
    cache = sub / "packagecache"
    if cache.is_dir():
        print(f"removing {cache.relative_to(ROOT)}", flush=True)
        shutil.rmtree(cache)
    for dirpath, dirnames, _filenames in os.walk(sub, topdown=True):
        # ``src/tests`` and ``src/doc`` are crate modules. cargo still
        # parses them, so only top-level junk directories go.
        rel_dir = Path(dirpath).relative_to(sub)
        inside_src = "src" in rel_dir.parts
        for name in list(dirnames):
            rel = rel_dir / name
            kept = any(
                rel == keep or keep.is_relative_to(rel) or rel.is_relative_to(keep)
                for keep in KEEP_PREFIXES
            )
            if inside_src or kept or name not in JUNK_DIRS:
                continue
            path = Path(dirpath) / name
            print(f"removing {path.relative_to(ROOT)}", flush=True)
            shutil.rmtree(path)
            dirnames.remove(name)


def _features_for(crate: Path) -> str:
    for key, features in CRATE_FEATURES.items():
        if crate.name == key or crate.name.startswith(key + "-"):
            return features
    return ""


def _needed_crates(crate: Path) -> set[tuple[str, str]]:
    env = cargo_env()
    env["CARGO_NET_OFFLINE"] = "true"
    # The vendor config makes cargo treat path dependencies that live in
    # vendor/ as registry crates and then demand a checksum they do not have.
    # Metadata only needs the resolve, which the cargo cache from `cargo
    # vendor` already holds.
    config = crate / ".cargo" / "config.toml"
    hidden = crate / ".cargo" / "config.toml.prune-hide"
    moved = False
    if config.is_file():
        config.rename(hidden)
        moved = True
    needed: set[tuple[str, str]] = set()
    features = _features_for(crate)
    try:
        return _needed_crates_query(crate, env, features, needed)
    finally:
        if moved:
            hidden.rename(config)


def _needed_crates_query(
    crate: Path,
    env: dict[str, str],
    features: str,
    needed: set[tuple[str, str]],
) -> set[tuple[str, str]]:
    for platform in WHEEL_PLATFORMS:
        cmd = [
            "cargo",
            "metadata",
            "--locked",
            "--format-version",
            "1",
            "--filter-platform",
            platform,
            "--manifest-path",
            str(crate / "Cargo.toml"),
        ]
        if features:
            cmd.extend(["--features", features])
        proc = subprocess.run(
            cmd,
            cwd=crate,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise SystemExit(
                f"{' '.join(cmd)} failed:\n{proc.stderr}"
            )
        data = json.loads(proc.stdout)
        packages = {pkg["id"]: (pkg["name"], pkg["version"]) for pkg in data["packages"]}
        nodes = {node["id"]: node for node in data["resolve"]["nodes"]}
        stack = [data["resolve"]["root"]]
        seen: set[str] = set()
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            needed.add(packages[current])
            for dep in nodes[current].get("deps", []):
                kinds = {item.get("kind") for item in dep.get("dep_kinds", [])}
                if kinds and kinds <= {"dev"}:
                    continue
                stack.append(dep["pkg"])
    return needed


def _path_vendor_dirs(crate: Path) -> set[str]:
    """Directories Cargo.toml names as path dependencies under vendor/."""
    names: set[str] = set()
    for manifest in crate.rglob("Cargo.toml"):
        if "vendor" in manifest.relative_to(crate).parts:
            continue
        text = manifest.read_text(encoding="utf-8", errors="replace")
        for token in text.split("vendor/"):
            name = token.split('"', 1)[0].split("'", 1)[0].strip().rstrip("/")
            if name and "/" not in name and " " not in name:
                names.add(name)
    return names


def prune_unused_crates() -> None:
    """Drop vendored crates the wheel's feature set never compiles."""
    for crate in cargo_roots():
        vendor = crate / "vendor"
        if not vendor.is_dir():
            continue
        try:
            resolved = _needed_crates(crate)
        except SystemExit as exc:
            print(f"keeping {crate.relative_to(ROOT)} vendor: {exc}", flush=True)
            continue
        needed = {f"{name}-{version}" for name, version in resolved}
        needed |= _path_vendor_dirs(crate)
        removed = 0
        for child in list(vendor.iterdir()):
            if not child.is_dir() or child.name in needed:
                continue
            shutil.rmtree(child)
            removed += 1
        print(
            f"pruned {removed} unused crates from {crate.relative_to(ROOT)}",
            flush=True,
        )


def main() -> int:
    os.chdir(ROOT)
    refresh_stale_wraps()
    download_wraps()
    stamp_wrap_revisions()
    setup_wheel_build()
    # A configure can pull a wrap that was not on disk yet.
    download_wraps()
    stamp_wrap_revisions()
    warn_unlocked()
    count = vendor_crates()
    drop_unused_vendors({(crate / "vendor").resolve() for crate in cargo_roots()})
    prune_unused_crates()
    prune_unneeded_trees()
    prune_core_math()
    strip_vcs_and_build_trees()
    if count == 0:
        print("no Cargo.lock files under subprojects/", file=sys.stderr)
        return 1
    print(f"prepared {count} cargo trees for an offline sdist")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
