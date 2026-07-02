"""ASV benchmarks for PET-MAD dimer saddle-point search.

Runs the gprd binary with the PET-MAD machine-learning potential to measure
SCG curvature mode performance (exact directional Hessian vs finite-difference
probe) at varying MPI rank counts.

Requires:
  - petbuild-eigen or petbuild-scalapack built via scripts/setup_petbuild.sh
  - bench_data/petmad/pos.con and bench_data/petmad/pet-mad.pt

Parametrized over (curvature_mode, nprocs).
"""

from pathlib import Path
import os
import re
import subprocess
import time


REPO_ROOT = Path(__file__).resolve().parent.parent


def _site_packages():
    import site

    return site.getsitepackages()[0]


def _torch_version():
    import torch

    v = torch.__version__.split(".")[:2]
    return f"{v[0]}.{v[1]}"


def _env_for_metatomic():
    sp = _site_packages()
    tv = _torch_version()
    ld_paths = [
        f"{sp}/vesin/lib",
        f"{sp}/torch/lib",
        f"{sp}/metatensor/lib",
        f"{sp}/metatensor/torch/torch-{tv}/lib",
        f"{sp}/metatomic/torch/torch-{tv}/lib",
        os.environ.get("LD_LIBRARY_PATH", ""),
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(p for p in ld_paths if p)
    env["OMP_NUM_THREADS"] = "1"
    return env


def _run_gprd(mode, nprocs, backend, uncertainty_mode="map"):
    build_dir = REPO_ROOT / f"petbuild-{backend}"
    binary = build_dir / "gprd"
    pos = REPO_ROOT / "bench_data/petmad/pos.con"
    model = REPO_ROOT / "bench_data/petmad/pet-mad.pt"

    if not binary.exists():
        raise RuntimeError(
            f"{binary} not found. Run 'pixi run -e scalapack build-petbuild-{backend}'"
        )

    cmd = [
        str(binary),
        "--pos",
        str(pos),
        "--potential",
        "metatomic",
        "--model",
        str(model),
        "--curvature-mode",
        mode,
        "--uncertainty-mode",
        uncertainty_mode,
    ]
    if nprocs > 1:
        cmd = ["mpirun", "-n", str(nprocs)] + cmd

    env = _env_for_metatomic()
    start = time.monotonic()
    result = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    wall = time.monotonic() - start

    # Extract elapsed time from gprd's own report
    m = re.search(r"Elapsed time:\s*([0-9.]+)s", result.stdout)
    elapsed = float(m.group(1)) if m else wall
    return elapsed, wall


class TimePetMadCurvature:
    """Time PET-MAD saddle search with exact vs FD curvature at np=1,2,4."""

    params = [["exact", "finite_difference"], [1, 2, 4]]
    param_names = ["curvature_mode", "nprocs"]
    timeout = 900
    number = 1
    repeat = 3

    def setup(self, mode, nprocs):
        backend = "eigen" if nprocs == 1 else "scalapack"
        build_dir = REPO_ROOT / f"petbuild-{backend}"
        if not (build_dir / "gprd").exists():
            raise RuntimeError(
                f"Build missing: {build_dir}. Run setup_petbuild.sh {backend}"
            )

    def time_saddle_search(self, mode, nprocs):
        backend = "eigen" if nprocs == 1 else "scalapack"
        _run_gprd(mode, nprocs, backend)


class TimePetMadUncertainty:
    """Time PET-MAD saddle search swept over --uncertainty-mode.

    MAP is the default fast path (point-estimate predict, one Cholesky per
    call). LAPLACE is the Rue et al. CCD mixture (1 + 2p + 2^p grid points
    per predict, ~100x more work per call but captures hyperparameter
    uncertainty). BMA is the dense uniform grid (kept as a reference path
    but not plumbed through AtomicDimer; falls back to MAP at this call
    site).

    Expectation on CuH2 (216 Cu + 2 H, 7 image evaluations): MAP and
    LAPLACE produce bit-identical saddles in comparable wall-time because
    the dimer has few predict calls per iteration. On larger PET-MAD
    systems with more acquisition iterations the delta can surface; the
    parametric exists for that larger comparison.
    """

    params = [["exact", "finite_difference"], [1], ["map", "laplace", "bma"]]
    param_names = ["curvature_mode", "nprocs", "uncertainty_mode"]
    timeout = 900
    number = 1
    repeat = 3

    def setup(self, mode, nprocs, uncertainty_mode):
        backend = "eigen"
        build_dir = REPO_ROOT / f"petbuild-{backend}"
        if not (build_dir / "gprd").exists():
            raise RuntimeError(
                f"Build missing: {build_dir}. Run setup_petbuild.sh {backend}"
            )

    def time_saddle_search(self, mode, nprocs, uncertainty_mode):
        backend = "eigen"
        _run_gprd(mode, nprocs, backend, uncertainty_mode=uncertainty_mode)
