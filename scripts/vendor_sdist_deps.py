#!/usr/bin/env python3
"""Put the wheel's Meson wraps and crate cache on disk so an offline bundle builds.

``python -m build --sdist -Cdist-args=--include-subprojects`` configures with
the setup args in ``pyproject.toml`` and then runs
``meson dist --include-subprojects``. That archive contains only the
subprojects the configure step actually used. A wrap-git checkout is a git
worktree, and ``meson dist`` packs a git worktree with ``git archive``, which
drops uncommitted patches. This script downloads the wraps, deletes every
``.git`` under ``subprojects/`` so the dist copies the patched tree, and fills
``subprojects/cargo-home`` with the crates the wheel targets resolve.
``scripts/pack_cargo_home.py`` copies that gitignored cache into the archive.

The default ``python -m build --sdist`` (without ``--include-subprojects``)
produces the thin PyPI source distribution without running this script.

Run this from the repository root before
``python -m build --sdist -Cdist-args=--include-subprojects``.
The download needs a network. The vendored bundle it prepares does not.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from apply_wrap_overlays import diff_targets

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
    "rgdesc",
    "rgmin",
    "rgpot",
    "rgsaddle",
    "rgsafemath",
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
    # Use the same Git transport configuration for wraps and Cargo pins.
    env.setdefault("CARGO_NET_GIT_FETCH_WITH_CLI", "true")
    env.setdefault("LIBCLANG_PATH", "/usr/lib/llvm-18/lib")
    # This image's `c++` is clang without a libstdc++ link. The wheel
    # configure uses the same gcc the manylinux image uses.
    env.setdefault("CC", "gcc")
    env.setdefault("CXX", "g++")
    env.setdefault("FC", "gfortran")
    # Resolve vendor dependencies with the same compiler as the wheel build.
    rust_version = (ROOT / "scripts" / "rust-version").read_text().strip()
    env.setdefault("RUSTUP_TOOLCHAIN", rust_version)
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


def prepare_rgpot_for_wheels() -> None:
    rgpot = ROOT / "subprojects" / "rgpot"
    # The pinned rgpot parses plugin numbers with strtod_l on Apple
    # libc++, so the wheel needs no floating-point parsing overlay.

    vesin = rgpot / "third_party" / "vesin"
    # On case-insensitive filesystems, an older vesin VERSION file shadowed
    # C++ <version> when third_party/vesin was on the include path. Pinned
    # rgpot revisions that renamed VERSION to VESIN_VERSION need no rewrite,
    # keeping vendored and thin source distributions identical.
    if not (vesin / "VERSION").is_file():
        return
    include = vesin / "include"
    include.mkdir(exist_ok=True)
    shutil.copyfile(vesin / "vesin.h", include / "vesin.h")

    include_paths = {
        "meson.build": "include_directories('third_party/vesin')",
        "CMakeLists.txt": "/third_party/vesin>",
    }
    for filename, original in include_paths.items():
        build_file = rgpot / filename
        source = build_file.read_text(encoding="utf-8")
        isolated = original.replace("third_party/vesin", "third_party/vesin/include")
        if source.count(original) == 1 and isolated not in source:
            build_file.write_text(source.replace(original, isolated), encoding="utf-8")
        elif original in source or source.count(isolated) != 1:
            raise RuntimeError(f"unexpected vesin include path in {build_file}")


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
    fast_pair_list = base / "rgpot/CppCore/rgpot/nlist/fastnlist"
    for lock in base.rglob("Cargo.lock"):
        if any(part in {"vendor", "target", "packagecache"} for part in lock.parts):
            continue
        crate = lock.parent
        # rgpot enables this standalone static library on Rust 1.89 and newer,
        # regardless of the compiler that prepared the source distribution.
        if crate == fast_pair_list:
            roots.append(crate)
            continue
        # The other wheel Cargo targets have their own Meson projects.
        if crate.name not in {
            "rgdesc",
            "rgmin",
            "rgsaddle",
            "rgsafemath",
            "anneal",
            "linkcell",
            "minimage",
        } and not crate.name.startswith(("readcon-core", "readcon-db", "rgsaddle")):
            continue
        if (crate / "meson.build").is_file():
            roots.append(crate)
    # Library workspaces that do not track a Cargo.lock in git still need their
    # lockfile generated and crates vendored into the offline sdist.
    for name in ("rgdesc", "rgsafemath"):
        crate = base / name
        if (
            crate not in roots
            and (crate / "Cargo.toml").is_file()
            and (crate / "meson.build").is_file()
        ):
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
        if config.is_file() and "vendored-sources" in config.read_text(
            encoding="utf-8"
        ):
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
        print(
            "+", "cargo", "vendor", "--locked", str(crate.relative_to(ROOT)), flush=True
        )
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
        if (target / "CACHEDIR.TAG").is_file() or (
            target / ".rustc_info.json"
        ).is_file():
            shutil.rmtree(target)


# Features the wheel's Meson custom targets pass to cargo. An empty
# string means the crate's default features.
CRATE_FEATURES = {
    "anneal": "capi",
    "linkcell": "capi",
    "minimage": "capi",
    "rgsaddle": "capi",
}
# Workspace member compiled by Meson when a subproject uses a virtual Cargo
# workspace (where `cargo metadata` reports `resolve.root = null`).
# Root-package workspaces (linkcell, minimage) compile `resolve.root` and
# skip sibling members such as Python bindings.
CRATE_PACKAGES = {
    "rgdesc": "rgdesc-capi",
    "rgsafemath": "rgsafemath-capi",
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
KEEP_PREFIXES = (Path("rgpot/docs"),)
# Dependency builds and self-tests read these inputs from the source tree.
# rgpot's CppCore/meson.build reads tests/registry.txt at configure time
# whatever with_tests says, so without it the sdist does not configure.
KEEP_TEST_INPUTS = (
    Path("anneal/.github/workflows/ci.yml"),
    Path("anneal/.github/workflows/release.yml"),
    Path("anneal/docs/orgmode/reference/rust-api.org"),
    Path("anneal/paper/seeds.toml"),
    Path("anneal/CHANGELOG.md"),
    Path("rgpot/CppCore/tests/registry.txt"),
    Path("rgpot/CppCore/tests/test_schema_ledger.py"),
)
# ``tests``, ``examples`` and ``benches`` stay. Cargo refuses to load a
# manifest whose ``[[test]]`` / ``[[example]]`` / ``[[bench]]`` path is
# missing, even for ``cargo rustc --lib``.
JUNK_DIRS = {
    "docs",
    "doc",
    "paper",
    "papers",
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
    refreshed: set[str] = set()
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
        missing_test_input = any(
            not (sub / relative).is_file()
            for relative in KEEP_TEST_INPUTS
            if relative.parts[0] == directory
        )
        if recorded != revision or missing_test_input:
            print(
                f"refresh {directory} ({recorded or 'unrecorded'} -> {revision})",
                flush=True,
            )
            shutil.rmtree(dest)
            refreshed.add(directory)
    for child in list(sub.iterdir()):
        if not child.is_dir():
            continue
        if child.name in {"packagefiles", "packagecache"}:
            continue
        if (
            child.name.startswith(("readcon-core-", "readcon-db-"))
            and child.name not in current
        ):
            print(f"removing stale {child.name}", flush=True)
            shutil.rmtree(child)
            refreshed.add(child.name)
    remove_stale_wrap_redirects(refreshed)


def remove_stale_wrap_redirects(refreshed: set[str]) -> None:
    """Remove generated redirects whose refreshed checkout is absent.

    Meson reads redirects before downloading their parent wraps. Tracked
    redirects belong to the project and remain intact.
    """
    if not refreshed:
        return
    tracked = subprocess.run(
        ["git", "ls-files", "-z", "--", "subprojects/*.wrap"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    tracked_paths = set(tracked.stdout.decode().split("\0"))
    sub = ROOT / "subprojects"
    for wrap in sub.glob("*.wrap"):
        if wrap.relative_to(ROOT).as_posix() in tracked_paths:
            continue
        text = wrap.read_text(encoding="utf-8")
        if "[wrap-redirect]" not in text:
            continue
        match = re.search(r"^\s*filename\s*=\s*(.+?)\s*$", text, re.MULTILINE)
        if match is None:
            continue
        target = Path(match[1])
        if (
            target.parts
            and target.parts[0] in refreshed
            and not (sub / target).exists()
        ):
            print(f"removing stale redirect {wrap.name}", flush=True)
            wrap.unlink()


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
            (dest / ".gpridge-wrap-revision").write_text(
                revision + "\n", encoding="utf-8"
            )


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
        if (
            path.suffix == ".wc"
            or path.name.endswith("_mpfr.c")
            or path.name.startswith("check_")
        ):
            path.unlink()
    print("pruned core-math to exp, log and lgamma", flush=True)


def retained_vendor_inputs(subprojects: Path) -> set[Path]:
    return set(KEEP_TEST_INPUTS) | {
        path.relative_to(subprojects) for path in diff_targets(ROOT)
    }


def remove_vendor_tree(path: Path, retained_inputs: set[Path]) -> None:
    """Remove an unused tree while keeping test and wrap patch inputs."""
    retained = []
    for relative in retained_inputs:
        source = ROOT / "subprojects" / relative
        if source.is_relative_to(path) and source.is_file():
            retained.append(
                (source, source.read_bytes(), source.stat().st_mode & 0o777)
            )
    shutil.rmtree(path)
    for source, data, mode in retained:
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(data)
        source.chmod(mode)


def prune_unneeded_trees() -> None:
    """Remove unused vendor material and retain test and wrap patch inputs."""
    sub = ROOT / "subprojects"
    if not sub.is_dir():
        return
    retained_inputs = retained_vendor_inputs(sub)
    cache = sub / "packagecache"
    if cache.is_dir():
        print(f"removing {cache.relative_to(ROOT)}", flush=True)
        shutil.rmtree(cache)
    for dirpath, dirnames, filenames in os.walk(sub, topdown=True):
        if Path(dirpath) == CARGO_HOME_DIR or CARGO_HOME_DIR in Path(dirpath).parents:
            dirnames.clear()
            continue
        # ``src/tests`` and ``src/doc`` are crate modules. cargo still
        # parses them, so only top-level junk directories go.
        rel_dir = Path(dirpath).relative_to(sub)
        if len(rel_dir.parts) == 1:
            for name in filenames:
                if (
                    name.endswith(".md")
                    and rel_dir / name not in retained_inputs
                    and not name.upper().startswith(
                        (
                            "README",
                            "CHANGELOG",  # Wrap patches can update release notes.
                            "LICENSE",
                            "COPYING",
                            "NOTICE",
                            "AUTHORS",
                            "COPYRIGHT",
                            "ACKNOWLEDG",
                            "CITATION",
                            "THIRD_PARTY",
                        )
                    )
                ):
                    (Path(dirpath) / name).unlink()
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
            remove_vendor_tree(path, retained_inputs)
            dirnames.remove(name)


def _features_for(crate: Path) -> str:
    for key, features in CRATE_FEATURES.items():
        if crate.name == key or crate.name.startswith(key + "-"):
            return features
    return ""


def _target_package_for(crate: Path) -> str | None:
    for key, package in CRATE_PACKAGES.items():
        if crate.name == key or crate.name.startswith(key + "-"):
            return package
    return None


def _resolved_packages(data: dict, crate: Path) -> set[tuple[str, str]]:
    """Packages reachable from the compiled wheel target without dev-only edges."""
    packages = {pkg["id"]: (pkg["name"], pkg["version"]) for pkg in data["packages"]}
    resolve = data["resolve"]
    nodes = {node["id"]: node for node in resolve["nodes"]}
    target_name = _target_package_for(crate)
    if target_name is not None:
        workspace_members = set(data.get("workspace_members", ()))
        candidates = [
            pkg["id"]
            for pkg in data["packages"]
            if pkg["name"] == target_name
            and (not workspace_members or pkg["id"] in workspace_members)
        ]
        if len(candidates) != 1:
            raise SystemExit(
                f"{crate}: expected one workspace member named {target_name!r}, "
                f"found {len(candidates)}"
            )
        start = candidates[0]
    else:
        start = resolve.get("root")
        if start is None:
            raise SystemExit(
                f"{crate}: virtual workspace has no CRATE_PACKAGES target entry"
            )
    resolved: set[tuple[str, str]] = set()
    stack = [start]
    seen: set[str] = set()
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        resolved.add(packages[current])
        for dep in nodes[current].get("deps", []):
            kinds = {item.get("kind") for item in dep.get("dep_kinds", [])}
            if kinds and kinds <= {"dev"}:
                continue
            stack.append(dep["pkg"])
    return resolved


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
            raise SystemExit(f"{' '.join(cmd)} failed:\n{proc.stderr}")
        data = json.loads(proc.stdout)
        needed.update(_resolved_packages(data, crate))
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


CARGO_HOME_DIR = ROOT / "subprojects" / "cargo-home"
_TARGET_PATH = re.compile(r'path = "((?:examples|tests|benches)/[^"]+)"')


def stub_manifest_targets(crate: Path) -> None:
    """Cargo parses example, test and bench paths even for ``cargo rustc --lib``."""
    manifest = crate / "Cargo.toml"
    if not manifest.is_file():
        return
    try:
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError:
        return
    rels: list[str] = []
    for key, folder in (
        ("example", "examples"),
        ("test", "tests"),
        ("bench", "benches"),
    ):
        for item in data.get(key, []):
            if not isinstance(item, dict) or "name" not in item:
                continue
            rels.append(str(item.get("path") or f"{folder}/{item['name']}.rs"))
    rels.extend(
        _TARGET_PATH.findall(manifest.read_text(encoding="utf-8", errors="replace"))
    )
    for rel in rels:
        dest = crate / rel
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("fn main() {}\n", encoding="utf-8")
        print(f"stubbed {dest.relative_to(ROOT)}", flush=True)


def fetch_wheel_crates() -> int:
    """Download the wheel targets into one cargo home and drop vendor copies.

    A vendor directory that replaces crates.io has to carry every locked
    crate, including Windows import libraries. ``cargo fetch --target``
    for the wheel targets does not. The wheel's cargo wrapper points
    ``CARGO_HOME`` at ``subprojects/cargo-home``, and the dist script
    copies that directory into the sdist.
    """
    home = CARGO_HOME_DIR
    if home.exists():
        shutil.rmtree(home)
    home.mkdir(parents=True)
    env = cargo_env()
    env.pop("CARGO_NET_OFFLINE", None)
    env["CARGO_HOME"] = str(home)
    roots = cargo_roots()
    for crate in roots:
        config = crate / ".cargo" / "config.toml"
        if config.is_file() and "vendored-sources" in config.read_text(
            encoding="utf-8"
        ):
            config.unlink()
        stub_manifest_targets(crate)
        if not (crate / "Cargo.lock").is_file():
            lock_cmd = [
                "cargo",
                "generate-lockfile",
                "--manifest-path",
                str(crate / "Cargo.toml"),
            ]
            print("+", " ".join(lock_cmd), flush=True)
            subprocess.run(lock_cmd, cwd=crate, env=env, check=True)
        cmd = [
            "cargo",
            "fetch",
            "--locked",
            "--manifest-path",
            str(crate / "Cargo.toml"),
        ]
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=crate, env=env, check=True)
        keep = _path_vendor_dirs(crate)
        vendor = crate / "vendor"
        if vendor.is_dir():
            for child in list(vendor.iterdir()):
                if child.name in keep:
                    continue
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            if not any(vendor.iterdir()):
                shutil.rmtree(vendor)
        print(f"fetched {crate.relative_to(ROOT)}", flush=True)
    vendor_git_packages(home, roots, env)
    prune_cargo_home(home, roots)
    extracted = home / "registry" / "src"
    if extracted.is_dir():
        shutil.rmtree(extracted)
    print(f"cargo home {home.relative_to(ROOT)}", flush=True)
    return len(roots)


def vendor_git_packages(home: Path, roots: list[Path], env: dict[str, str]) -> None:
    """Keep Cargo's checksummed source copies of the pinned Git packages."""
    manifests: list[Path] = []
    packages: set[str] = set()
    for root in sorted(roots):
        lockfile = tomllib.loads((root / "Cargo.lock").read_text(encoding="utf-8"))
        git_packages = {
            f"{package['name']}-{package['version']}"
            for package in lockfile["package"]
            if package.get("source", "").startswith("git+")
        }
        if git_packages:
            manifests.append(root / "Cargo.toml")
            packages.update(git_packages)
    if not manifests:
        return

    directory = home / "git-vendor"
    cmd = ["cargo", "vendor", "--offline", "--locked", "--versioned-dirs"]
    cmd.extend(["--manifest-path", str(manifests[0])])
    for manifest in manifests[1:]:
        cmd.extend(["--sync", str(manifest)])
    cmd.append(str(directory))
    print("+", " ".join(cmd), flush=True)
    output = subprocess.check_output(cmd, cwd=manifests[0].parent, env=env, text=True)
    sources = tomllib.loads(output)["source"]
    git_sources = {name: values for name, values in sources.items() if "git" in values}
    for replacement in {source["replace-with"] for source in git_sources.values()}:
        # Cargo resolves config paths relative to the parent of CARGO_HOME.
        git_sources[replacement] = {"directory": f"{home.name}/{directory.name}"}
    config = []
    for name, values in sorted(git_sources.items()):
        config.append(f"[source.{json.dumps(name)}]")
        config.extend(f"{key} = {json.dumps(value)}" for key, value in values.items())
        config.append("")
    (home / "config.toml").write_text("\n".join(config), encoding="utf-8")
    # Registry packages use the compressed registry cache instead.
    for path in directory.iterdir():
        if path.name not in packages:
            shutil.rmtree(path)


def _wheel_features(crate: Path, cargo_options: dict[str, str]) -> str:
    readcon_features = {
        "readcon-core": "local_dynamic_tls",
        "readcon-db": "capi",
    }
    for project, required in readcon_features.items():
        if crate.name == project or crate.name.startswith(f"{project}-"):
            configured = cargo_options[f"{project}:cargo_features"]
            return f"{required},{configured}" if configured else required
    if crate.name == "rgmin" or crate.name.startswith("rgmin-"):
        return "capi,highs"
    # The capi cdylib is what the default build compiles. The checkout
    # directory is rgsaddle-headers here and rgsaddle when the wrap is renamed.
    if crate.name == "rgsaddle" or crate.name.startswith("rgsaddle-"):
        return "capi"
    return _features_for(crate)


def prune_cargo_home(home: Path, roots: list[Path]) -> None:
    """Drop cached crates the wheel targets never resolve.

    ``cargo fetch`` downloads every lockfile package, including Windows
    import libraries and unused features. The metadata resolve for the
    four wheel platforms is the set ``cargo --offline`` actually looks up.
    """
    env = cargo_env()
    env["CARGO_NET_OFFLINE"] = "true"
    env["CARGO_HOME"] = str(home)
    meson_options = BUILD / "meson-info" / "intro-buildoptions.json"
    cargo_options = {
        option["name"]: option["value"]
        for option in json.loads(meson_options.read_text(encoding="utf-8"))
        if option["name"].endswith(":cargo_features")
    }
    needed: set[str] = set()
    for crate in roots:
        features = _wheel_features(crate, cargo_options)
        for platform in WHEEL_PLATFORMS:
            cmd = [
                "cargo",
                "metadata",
                "--offline",
                "--locked",
                "--format-version",
                "1",
                "--manifest-path",
                str(crate / "Cargo.toml"),
                "--filter-platform",
                platform,
            ]
            if features:
                cmd.extend(["--features", features])
            proc = subprocess.run(
                cmd, env=env, check=False, capture_output=True, text=True
            )
            if proc.returncode != 0:
                raise SystemExit(f"{' '.join(cmd)} failed:\n{proc.stderr}")
            data = json.loads(proc.stdout)
            for name, version in _resolved_packages(data, crate):
                needed.add(f"{name}-{version}")
    removed = 0
    for crate_file in (home / "registry" / "cache").glob("*/*.crate"):
        if crate_file.name[: -len(".crate")] in needed:
            continue
        crate_file.unlink()
        removed += 1
    print(f"pruned {removed} cached crates the wheel resolve does not use", flush=True)


def stub_windows_import_libs() -> None:
    """Shrink the Windows GNU import libraries cargo still looks up.

    ``pc-windows-gnu`` crates are static import libraries. None of the
    wheel targets link them, but replacing crates.io with the vendor
    directory makes cargo require the packages to exist. Empty files
    with matching checksums satisfy that lookup.
    """
    import hashlib

    base = ROOT / "subprojects"
    if not base.is_dir():
        return
    for vendor in base.rglob("vendor"):
        if not vendor.is_dir() or vendor.name != "vendor":
            continue
        if any(part == "vendor" for part in vendor.relative_to(base).parts[:-1]):
            continue
        for crate in vendor.iterdir():
            if "pc-windows-gnu" not in crate.name or not crate.is_dir():
                continue
            checksum = crate / ".cargo-checksum.json"
            if not checksum.is_file():
                continue
            data = json.loads(checksum.read_text(encoding="utf-8"))
            files = data.get("files", {})
            changed = False
            for rel in list(files):
                if not (rel.startswith("lib/") and rel.endswith(".a")):
                    continue
                path = crate / rel
                if not path.is_file() or path.stat().st_size <= 1:
                    continue
                payload = b"\n"
                path.write_bytes(payload)
                files[rel] = hashlib.sha256(payload).hexdigest()
                changed = True
            if changed:
                data["files"] = files
                checksum.write_text(
                    json.dumps(data, separators=(",", ":")),
                    encoding="utf-8",
                )
                print(f"stubbed import libs in {crate.relative_to(ROOT)}", flush=True)


def drop_cpp_test_trees() -> None:
    """Retain test and wrap patch inputs within the unused C++ fixture trees."""
    sub = ROOT / "subprojects"
    retained_inputs = retained_vendor_inputs(sub)
    for rel in (
        "rgpot/CppCore/tests",
        "rgpot/CppCore/examples",
        "rgpot/tests",
    ):
        path = ROOT / "subprojects" / rel
        if path.is_dir():
            print(f"removing {path.relative_to(ROOT)}", flush=True)
            remove_vendor_tree(path, retained_inputs)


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
    prepare_rgpot_for_wheels()
    setup_wheel_build()
    # A configure can pull a wrap that was not on disk yet.
    download_wraps()
    stamp_wrap_revisions()
    warn_unlocked()
    count = fetch_wheel_crates()
    prune_unneeded_trees()
    drop_cpp_test_trees()
    prune_core_math()
    strip_vcs_and_build_trees()
    if count == 0:
        print("no Cargo.lock files under subprojects/", file=sys.stderr)
        return 1
    print(f"prepared {count} cargo trees for an offline sdist")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
