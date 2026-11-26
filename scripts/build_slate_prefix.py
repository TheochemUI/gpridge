#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# ///
"""Build and install a tagged SLATE release into a local prefix."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path


DEFAULT_TAG = "v2025.05.28"
DEFAULT_REPO = "https://github.com/icl-utk-edu/slate.git"


def run(argv: list[str], env: dict[str, str]) -> None:
    print("+", " ".join(argv), flush=True)
    subprocess.run(argv, check=True, env=env)


def prepend_env(env: dict[str, str], name: str, value: Path) -> None:
    old = env.get(name)
    env[name] = str(value) if not old else f"{value}{os.pathsep}{old}"


def build_env(env_prefix: Path | None, install_prefix: Path) -> dict[str, str]:
    env = os.environ.copy()
    if env_prefix is not None:
        prepend_env(env, "PATH", env_prefix / "bin")
        prepend_env(env, "LD_LIBRARY_PATH", env_prefix / "lib")
        prepend_env(env, "LIBRARY_PATH", env_prefix / "lib")
        prepend_env(env, "CMAKE_PREFIX_PATH", env_prefix)
        prepend_env(env, "PKG_CONFIG_PATH", env_prefix / "lib" / "pkgconfig")

    prepend_env(env, "CMAKE_PREFIX_PATH", install_prefix)
    prepend_env(env, "LD_LIBRARY_PATH", install_prefix / "lib")
    prepend_env(env, "LIBRARY_PATH", install_prefix / "lib")
    return env


def ensure_source(args: argparse.Namespace, env: dict[str, str]) -> None:
    source_dir = args.source_dir
    if not (source_dir / ".git").exists():
        source_dir.parent.mkdir(parents=True, exist_ok=True)
        run(
            [
                "git",
                "clone",
                "--recursive",
                "--depth",
                "1",
                "--branch",
                args.tag,
                args.repo,
                str(source_dir),
            ],
            env,
        )
    else:
        run(
            ["git", "-C", str(source_dir), "fetch", "--depth", "1", "origin", args.tag],
            env,
        )
        run(["git", "-C", str(source_dir), "checkout", args.tag], env)
        run(
            [
                "git",
                "-C",
                str(source_dir),
                "submodule",
                "update",
                "--init",
                "--recursive",
            ],
            env,
        )


def cmake_configure(args: argparse.Namespace, env: dict[str, str]) -> None:
    args.build_dir.mkdir(parents=True, exist_ok=True)
    args.prefix.mkdir(parents=True, exist_ok=True)
    compilers = {}
    for language, executable in (("CXX", "mpicxx"), ("Fortran", "mpifort")):
        compiler = shutil.which(executable, path=env.get("PATH"))
        if compiler is None:
            raise FileNotFoundError(f"MPI compiler not found: {executable}")
        compilers[language] = os.path.abspath(compiler)
    run(
        [
            "cmake",
            "-S",
            str(args.source_dir),
            "-B",
            str(args.build_dir),
            # BLAS++ must detect its Fortran ABI on each configuration;
            # its cached library paths omit the name-mangling definitions.
            "-Ublas*_cached",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_INSTALL_PREFIX={args.prefix}",
            "-DBUILD_TESTING=off",
            "-Dbuild_tests=off",
            f"-Dgpu_backend={args.gpu_backend}",
            "-Dblas=openblas",
            f"-DCMAKE_CXX_COMPILER={compilers['CXX']}",
            f"-DCMAKE_Fortran_COMPILER={compilers['Fortran']}",
        ],
        env,
    )


def apply_source_patches(source_dir: Path, env: dict[str, str]) -> None:
    """Apply SLATE task-dependency and 64-byte host-tile alignment patches."""
    patches_dir = Path(__file__).resolve().parent.parent / "patches"
    command = ["git", "-C", str(source_dir), "apply", "--unidiff-zero"]
    for name in (
        "slate-trtri-dependencies.patch",
        "slate-deterministic-host-tiles.patch",
    ):
        patch = patches_dir / name
        present = subprocess.run(
            command + ["--reverse", "--check", str(patch)],
            env=env,
            capture_output=True,
        )
        if present.returncode == 0:
            continue
        run(command + ["--check", str(patch)], env)
        run(command + [str(patch)], env)


def cmake_jobs(requested: int) -> int:
    if requested > 0:
        return requested
    for key in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        raw = os.environ.get(key, "")
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
    return os.cpu_count() or 2


def cmake_build(args: argparse.Namespace, env: dict[str, str]) -> None:
    jobs = cmake_jobs(args.jobs)
    run(
        [
            "cmake",
            "--build",
            str(args.build_dir),
            "--target",
            "install",
            "--parallel",
            str(jobs),
        ],
        env,
    )


def parse_args() -> argparse.Namespace:
    cache_root = Path.home() / ".cache" / "gpr_optim" / "slate"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=DEFAULT_TAG)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument(
        "--source-dir", type=Path, default=cache_root / f"src-{DEFAULT_TAG}"
    )
    parser.add_argument(
        "--build-dir", type=Path, default=cache_root / f"build-{DEFAULT_TAG}"
    )
    parser.add_argument(
        "--prefix", type=Path, default=cache_root / f"prefix-{DEFAULT_TAG}"
    )
    parser.add_argument("--env-prefix", type=Path, default=None)
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="cmake --parallel (0 = SLURM_CPUS_PER_TASK or nproc, not the "
        "login-node cpu_count of a busy login or a 96-thread oversubscribe)",
    )
    # SLATE's device offload is the reason to prefer it over ScaLAPACK;
    # a "none" build makes slate::num_devices() report 0 and every
    # Target::Devices request silently degrade to host execution.
    parser.add_argument(
        "--gpu-backend",
        default="none",
        choices=["none", "cuda", "hip", "sycl"],
        help="SLATE device backend (default none; use cuda for GPU offload)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = build_env(args.env_prefix, args.prefix)
    ensure_source(args, env)
    apply_source_patches(args.source_dir, env)
    cmake_configure(args, env)
    cmake_build(args, env)
    print(args.prefix)


if __name__ == "__main__":
    main()
