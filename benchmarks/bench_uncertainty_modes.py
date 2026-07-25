"""ASV benchmarks for the uncertainty modes under SCALAPACK / MPI.

Same shape as ``eOn/benchmarks/bench_eonclient.py``: subprocess-driven
benchmarks that invoke the gprd binary across the (system, mode, np)
matrix. Each scenario records:

    time_dimer       wall-clock time of the full dimer search
    peakmem_dimer    peak resident memory (RSS)
    track_force_calls    integer count of accurate-potential evaluations
    track_endpoint       converged endpoint energy (eV)

The headline modes:

    map        point estimate (theta_star refit every outer iter)
    laplace    CCD-mixture mean + variance (Rue 2009 INLA)
    bma        Bayesian model averaging over the full hp grid (reference;
               slow, used to validate the LAPLACE approximation)
    svgd       Stein-particle posterior (Liu & Wang 2016)

EB is not benched. After the iter-0 freeze fix (commit c5312459) EB
matches MAP on the predict path -- the Laplace-variance addition is
gated off by default (variance_accept_tau=0). The OMP / Eigen
single-process matrix lives in ``bench_uncertainty_modes_omp.py``.

The matrix:

    System   Modes                       np (mpirun -np)
    ------   -----                       ---------------
    cuh2     map / svgd / bma            1, 4, 8, 16
    petmad   map / laplace / svgd / bma  1, 4, 8, 16

cuh2 LAPLACE is not benched: the SexpAt NLML on cuh2 cold-start has
multiple basins (V8 in test_sympy_laplace.py shows H(log_ls, log_ls)
flips sign across the overfit/smooth boundary, so SCG can land in
the over-fit mode where the Laplace mixture's CCD grid points spill
into the wrong basin -- Williams & Rasmussen 2006 GPML s5.2). The
small-n claim was wrong shorthand; small n with a finite-precision
prior is the *easy* regime for Laplace (V7).

SVGD is slow on both cold-start CuH2 and warm-start PET-MAD; root
cause being investigated under ``GPOptim-svgd-warm-cold``. The MAP
equivalence bar holds for MAP / EB on PET-MAD.

Results land in ``.asv/results/<machine>/<commit>-<env>.json``.
``asv publish`` builds the HTML dashboard; ``asv-spyglass compare``
prints ratio tables.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUILD_DIR = REPO_ROOT / "build-scalapack-real"
PETMAD_DIR = REPO_ROOT / "bench_data" / "petmad"


def _gprd_binary() -> Path:
    """Locate the gprd binary, preferring an explicit env override."""
    override = os.environ.get("GPR_OPTIM_GPRD")
    if override:
        return Path(override)
    return Path(os.environ.get("GPR_OPTIM_BUILD_DIR", DEFAULT_BUILD_DIR)) / "gprd"


def _resolve_lib_dirs() -> str:
    """Resolve the runtime LD_LIBRARY_PATH for torch / metatensor / vesin.

    Mirrors the ``write_lib_dirs`` helper in ``scripts/bench_modes.sh`` so
    asv runs and shell-script runs share the same library resolution.
    """
    try:
        import torch  # type: ignore
    except ImportError:
        return ""
    site = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    tv = ".".join(torch.__version__.split("+", 1)[0].split(".")[:2])
    dirs = [site / "torch" / "lib", site / "metatensor" / "lib", site / "vesin" / "lib"]
    for pkg in ("metatensor", "metatomic"):
        base = site / pkg / "torch"
        cand = base / f"torch-{tv}"
        if cand.exists():
            dirs.append(cand / "lib")
        elif base.exists():
            dirs.extend(c / "lib" for c in sorted(base.glob("torch-*")) if c.is_dir())
    return ":".join(str(d) for d in dirs if d.exists())


def _bench_env() -> dict:
    """Build the environment for the gprd subprocess."""
    env = os.environ.copy()
    lib_dirs = _resolve_lib_dirs()
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = (
            lib_dirs + ":" + env.get("LD_LIBRARY_PATH", "")
        ).rstrip(":")
    # Match the shell script's pinning so distributed runs are
    # reproducible across the asv timeseries.
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


def _mpi_cmd(np: int) -> list[str]:
    return [
        "mpirun",
        "-x",
        "PATH",
        "-x",
        "LD_LIBRARY_PATH",
        "-x",
        "OMP_NUM_THREADS",
        "-x",
        "OPENBLAS_NUM_THREADS",
        "-x",
        "MKL_NUM_THREADS",
        "-np",
        str(np),
    ]


def _cuh2_args() -> list[str]:
    return ["--potential", "cuh2"]


def _petmad_args() -> list[str]:
    return [
        "--pos",
        str(PETMAD_DIR / "d016_pos.con"),
        "--orient",
        str(PETMAD_DIR / "d016_direction.dat"),
        "--config",
        str(PETMAD_DIR / "d016_params.bin"),
        "--potential",
        "metatomic",
        "--model",
        str(PETMAD_DIR / "pet-mad-s-v1.5.0.pt"),
    ]


_FORCE_RE = re.compile(rb"total number of image evaluations:\s*(\d+)")
_ENDPOINT_RE = re.compile(rb"^-\d+\.\d+", re.MULTILINE)


def _run_gprd(system: str, mode: str, np: int, cwd: Path) -> dict:
    """Invoke gprd, return wall time + parsed metrics. Raises on missing binary."""
    gprd = _gprd_binary()
    if not gprd.exists():
        raise FileNotFoundError(
            f"gprd not found at {gprd}; build the project first or set GPR_OPTIM_GPRD"
        )
    args = _cuh2_args() if system == "cuh2" else _petmad_args()
    cmd = _mpi_cmd(np) + [str(gprd), *args, "--uncertainty-mode", mode]
    start = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=_bench_env(),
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


# ---------------------------------------------------------------------------
# Parametrised benchmarks
# ---------------------------------------------------------------------------


class _ModesBase:
    """Common scaffolding: tmpdir per invocation, single shared cache.

    asv's ``setup_cache`` runs once per benchmark process; ``setup`` runs
    once per (params, repeat). We use ``setup_cache`` for any one-time
    binary discovery and ``setup`` for tmp-dir creation so concurrent
    parametrisations don't trample each other's working dirs.
    """

    timeout = 600
    repeat = 3
    number = 1
    warmup_time = 0
    rounds = 1
    processes = 1

    def setup(self, *params):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="asv_gpr_"))

    def teardown(self, *params):
        shutil.rmtree(self.tmpdir, ignore_errors=True)


class TimeUncertaintyModesCuH2(_ModesBase):
    """Wall time and peak memory across the (mode, np) matrix on CuH2.

    CuH2 LAPLACE is intentionally skipped (see module docstring).
    """

    params = [["map", "svgd", "bma"], [1, 4, 8, 16]]
    param_names = ["mode", "np"]

    def time_dimer(self, mode, np):
        result = _run_gprd("cuh2", mode, np, self.tmpdir)
        if result["exit_code"] != 0:
            raise RuntimeError(
                f"gprd cuh2 mode={mode} np={np} exited {result['exit_code']}"
            )

    def peakmem_dimer(self, mode, np):
        _run_gprd("cuh2", mode, np, self.tmpdir)

    def track_force_calls(self, mode, np):
        return _run_gprd("cuh2", mode, np, self.tmpdir)["force_calls"]

    track_force_calls.unit = "calls"

    def track_endpoint(self, mode, np):
        return _run_gprd("cuh2", mode, np, self.tmpdir)["endpoint"]

    track_endpoint.unit = "eV"


class TimeUncertaintyModesPetMad(_ModesBase):
    """Wall time and peak memory across the (mode, np) matrix on PET-MAD d016."""

    params = [["map", "laplace", "svgd", "bma"], [1, 4, 8, 16]]
    param_names = ["mode", "np"]

    def setup(self, mode, np):
        super().setup(mode, np)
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

    def time_dimer(self, mode, np):
        result = _run_gprd("petmad", mode, np, self.tmpdir)
        if result["exit_code"] != 0:
            raise RuntimeError(
                f"gprd petmad mode={mode} np={np} exited {result['exit_code']}"
            )

    def peakmem_dimer(self, mode, np):
        _run_gprd("petmad", mode, np, self.tmpdir)

    def track_force_calls(self, mode, np):
        return _run_gprd("petmad", mode, np, self.tmpdir)["force_calls"]

    track_force_calls.unit = "calls"

    def track_endpoint(self, mode, np):
        return _run_gprd("petmad", mode, np, self.tmpdir)["endpoint"]

    track_endpoint.unit = "eV"
