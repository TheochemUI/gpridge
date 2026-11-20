"""ASV and command-line benchmarks for the PET-MAD d016 saddle search.

Build with scripts/setup_petbuild.sh and prepare the d016 assets with
scripts/prepare_petmad_assets.py. The curvature benchmark compares exact and
finite-difference probes with fixed positions, orientation, and configuration.
"""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time


REPO_ROOT = Path(__file__).resolve().parent.parent
BACKENDS = ("eigen", "scalapack", "slate")


def _build_dir(backend):
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend: {backend}")
    override = os.environ.get(f"GPR_PETMAD_{backend.upper()}_BUILD_DIR")
    path = Path(override) if override else Path("build") / f"petmad-{backend}"
    return path if path.is_absolute() else REPO_ROOT / path


def _assets():
    path = Path(os.environ.get("GPR_PETMAD_ASSET_DIR", "bench_data/petmad"))
    if not path.is_absolute():
        path = REPO_ROOT / path
    return {
        "pos": path / "d016_pos.con",
        "orient": path / "d016_direction.dat",
        "config": path / "d016_params.bin",
        "model": path / "pet-mad-s-v1.5.0.pt",
    }


def _require_inputs(backend):
    build_dir = _build_dir(backend)
    binary = build_dir / "gprd"
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError(
            f"{binary} not executable. Run "
            f"'pixi run -e scalapack bash scripts/setup_petbuild.sh {backend}'"
        )
    assets = _assets()
    missing = [str(path) for path in assets.values() if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Missing PET-MAD assets: " + ", ".join(missing) + ". Run "
            "'pixi run -e petmad-assets prepare-petmad-assets'."
        )
    return binary, assets


def _env_for_metatomic(build_dir):
    env = os.environ.copy()
    runtime_paths = build_dir / "runtime-library-paths.txt"
    if runtime_paths.is_file():
        paths = [path for path in runtime_paths.read_text().splitlines() if path]
        paths.append(env.get("LD_LIBRARY_PATH", ""))
        env["LD_LIBRARY_PATH"] = ":".join(path for path in paths if path)
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[name] = "1"
    return env


def _run_gprd(mode, nprocs, backend, uncertainty_mode="map", show_output=False):
    if mode not in ("exact", "finite_difference", "nlml_hessian_vector"):
        raise ValueError(f"Unknown curvature mode: {mode}")
    if nprocs < 1:
        raise ValueError("nprocs must be positive")
    if backend == "eigen" and nprocs != 1:
        raise ValueError(
            "The Eigen benchmark uses one process; use scalapack or slate for MPI"
        )
    binary, assets = _require_inputs(backend)
    cmd = [str(binary)]
    for name, path in assets.items():
        cmd.extend([f"--{name}", str(path)])
    cmd.extend(
        [
            "--potential",
            "metatomic",
            "--curvature-mode",
            mode,
            "--uncertainty-mode",
            uncertainty_mode,
        ]
    )
    env = _env_for_metatomic(_build_dir(backend))
    if nprocs > 1:
        mpi = ["mpirun", "--bind-to", "core", "--map-by", "core", "-np", str(nprocs)]
        for name in (
            "PATH",
            "LD_LIBRARY_PATH",
            "RGSADDLE_LIBRARY",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            if name in env:
                mpi.extend(["-x", name])
        cmd = mpi + cmd
    # Each invocation owns its output files; input paths are absolute.
    with tempfile.TemporaryDirectory(prefix="gpr-petmad-") as workdir:
        start = time.monotonic()
        result = subprocess.run(
            cmd,
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        wall = time.monotonic() - start
    if show_output or result.returncode:
        print(result.stdout, end="")
        if result.stderr:
            import sys

            print(result.stderr, end="", file=sys.stderr)
    result.check_returncode()
    match = re.search(r"Elapsed time:\s*([0-9.]+)s", result.stdout)
    elapsed = float(match.group(1)) if match else wall
    return elapsed, wall


class TimePetMadCurvature:
    """Time exact and FD curvature using Eigen at np=1 and ScaLAPACK at np>1."""

    params = [["exact", "finite_difference"], [1, 2, 4]]
    param_names = ["curvature_mode", "nprocs"]
    timeout = 900
    number = 1
    repeat = 3

    def setup(self, mode, nprocs):
        _require_inputs("eigen" if nprocs == 1 else "scalapack")

    def time_saddle_search(self, mode, nprocs):
        backend = "eigen" if nprocs == 1 else "scalapack"
        _run_gprd(mode, nprocs, backend)


class TimePetMadUncertainty:
    """Time the d016 fixture with the selected predictive uncertainty mode."""

    params = [["exact", "finite_difference"], [1], ["map", "laplace", "bma"]]
    param_names = ["curvature_mode", "nprocs", "uncertainty_mode"]
    timeout = 900
    number = 1
    repeat = 3

    def setup(self, mode, nprocs, uncertainty_mode):
        _require_inputs("eigen")

    def time_saddle_search(self, mode, nprocs, uncertainty_mode):
        _run_gprd(mode, nprocs, "eigen", uncertainty_mode=uncertainty_mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--curvature-mode",
        choices=("exact", "finite_difference", "nlml_hessian_vector"),
        default="exact",
    )
    parser.add_argument("--nprocs", type=int, default=1)
    parser.add_argument("--backend", choices=BACKENDS, default="scalapack")
    parser.add_argument(
        "--uncertainty-mode", choices=("map", "laplace", "bma"), default="map"
    )
    args = parser.parse_args()
    elapsed, wall = _run_gprd(
        args.curvature_mode,
        args.nprocs,
        args.backend,
        args.uncertainty_mode,
        show_output=True,
    )
    print(f"PET-MAD timing: elapsed_s={elapsed:.6f} wall_s={wall:.6f}")


if __name__ == "__main__":
    main()
