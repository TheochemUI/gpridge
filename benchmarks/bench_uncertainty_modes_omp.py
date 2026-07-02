"""ASV benchmarks for the uncertainty modes under single-process Eigen
with OpenMP.

Companion to ``bench_uncertainty_modes.py`` (SCALAPACK / MPI). Split
into two files so the OMP and MPI tracks scale on independent axes
(``OMP_NUM_THREADS`` here, ``mpirun -np`` there) and have separate
timeout budgets.

The backend is chosen at meson configure time via
``-Dlinalg_backend={eigen,scalapack}``. The OMP track needs a build
configured with ``-Dlinalg_backend=eigen``.

Matrix:

    System   Modes                       OMP_NUM_THREADS
    ------   -----                       ---------------
    cuh2     map / svgd / bma            1, 4, 8, 16
    petmad   map / laplace / svgd / bma  1, 4, 8, 16

Same EB / cuh2-LAPLACE exclusions as the MPI track.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from pathlib import Path

# Reuse the helpers from the MPI-track file.
from .bench_uncertainty_modes import (  # type: ignore[no-redef]
    PETMAD_DIR,
    _bench_env,
    _cuh2_args,
    _gprd_binary,
    _petmad_args,
    _ENDPOINT_RE,
    _FORCE_RE,
)


def _omp_env(threads: int) -> dict:
    env = _bench_env()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    return env


def _run_gprd_omp(system: str, mode: str, threads: int, cwd: Path) -> dict:
    """Invoke the (single-process, OpenMP-threaded) gprd binary."""
    gprd = _gprd_binary()
    if not gprd.exists():
        raise FileNotFoundError(
            f"gprd not found at {gprd}; build with "
            "-Dlinalg_backend=eigen for the OMP track"
        )
    args = _cuh2_args() if system == "cuh2" else _petmad_args()
    cmd = [str(gprd), *args, "--uncertainty-mode", mode]
    start = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=_omp_env(threads),
        capture_output=True,
        timeout=600,
    )
    wall = time.perf_counter() - start

    out = proc.stdout + proc.stderr
    force_match = _FORCE_RE.findall(out)
    endpoint_match = _ENDPOINT_RE.search(out)
    return {
        "wall": wall,
        "force_calls": int(force_match[-1]) if force_match else 0,
        "endpoint": float(endpoint_match.group(0)) if endpoint_match else float("nan"),
        "exit_code": proc.returncode,
    }


class _OmpModesBase:
    timeout = 600
    repeat = 3
    number = 1
    warmup_time = 0
    rounds = 1
    processes = 1

    def setup(self, *params):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="asv_gpr_omp_"))

    def teardown(self, *params):
        shutil.rmtree(self.tmpdir, ignore_errors=True)


class TimeUncertaintyModesOmpCuH2(_OmpModesBase):
    """Wall time across (mode, OMP_NUM_THREADS) on CuH2, single-process."""

    params = [["map", "svgd", "bma"], [1, 4, 8, 16]]
    param_names = ["mode", "omp"]

    def time_dimer(self, mode, omp):
        result = _run_gprd_omp("cuh2", mode, omp, self.tmpdir)
        if result["exit_code"] != 0:
            raise RuntimeError(
                f"gprd cuh2 mode={mode} omp={omp} exited {result['exit_code']}"
            )

    def peakmem_dimer(self, mode, omp):
        _run_gprd_omp("cuh2", mode, omp, self.tmpdir)

    def track_force_calls(self, mode, omp):
        return _run_gprd_omp("cuh2", mode, omp, self.tmpdir)["force_calls"]

    track_force_calls.unit = "calls"

    def track_endpoint(self, mode, omp):
        return _run_gprd_omp("cuh2", mode, omp, self.tmpdir)["endpoint"]

    track_endpoint.unit = "eV"


class TimeUncertaintyModesOmpPetMad(_OmpModesBase):
    """Wall time across (mode, OMP_NUM_THREADS) on PET-MAD d016."""

    params = [["map", "laplace", "svgd", "bma"], [1, 4, 8, 16]]
    param_names = ["mode", "omp"]

    def setup(self, mode, omp):
        super().setup(mode, omp)
        for asset in (
            "d016_pos.con",
            "d016_direction.dat",
            "d016_params.bin",
            "pet-mad-s-v1.5.0.pt",
        ):
            if not (PETMAD_DIR / asset).exists():
                raise RuntimeError(
                    f"PET-MAD asset {asset!r} missing under {PETMAD_DIR}; "
                    "run `pixi run -e petmad-assets prepare-petmad-assets` first"
                )

    def time_dimer(self, mode, omp):
        result = _run_gprd_omp("petmad", mode, omp, self.tmpdir)
        if result["exit_code"] != 0:
            raise RuntimeError(
                f"gprd petmad mode={mode} omp={omp} exited {result['exit_code']}"
            )

    def peakmem_dimer(self, mode, omp):
        _run_gprd_omp("petmad", mode, omp, self.tmpdir)

    def track_force_calls(self, mode, omp):
        return _run_gprd_omp("petmad", mode, omp, self.tmpdir)["force_calls"]

    track_force_calls.unit = "calls"

    def track_endpoint(self, mode, omp):
        return _run_gprd_omp("petmad", mode, omp, self.tmpdir)["endpoint"]

    track_endpoint.unit = "eV"
