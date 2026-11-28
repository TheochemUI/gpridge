"""Smoke test for the gprn NEB chain driver.

Verifies the binary that ships with the build (build-scalapack-real/
gprn or build/gprn) parses two .con files and completes without dying.
HDF5-enabled builds must write the requested path; no-HDF5 builds must
report the disabled output path explicitly. Uses a tiny LJ 3-atom
fixture so the run finishes in seconds even on a single rank.

Skipped when the gprn binary or .con fixtures are missing (e.g. on a
build that omitted -Dwith_tests=true or pre Stream A merge).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest


def _find_gprn() -> Path | None:
    repo = Path(__file__).resolve().parents[2]
    requested = os.environ.get("GPRN_BIN")
    if requested:
        cand = Path(requested)
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
        raise AssertionError(f"GPRN_BIN is not executable: {cand}")

    build_dir = os.environ.get("GPRIDGE_BUILD_DIR")
    if build_dir:
        cand = Path(build_dir) / "gprn"
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
        raise AssertionError(f"GPRIDGE_BUILD_DIR has no executable gprn: {cand}")

    candidates = [
        repo / "bld-gprn" / "gprn",
        repo / "bld-neb-tests" / "gprn",
        repo / "bbdir" / "gprn",
        repo / "build-scalapack-real" / "gprn",
        repo / "build" / "gprn",
        repo / "build-debug" / "gprn",
    ]
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    on_path = shutil.which("gprn")
    return Path(on_path) if on_path else None


GPRN = _find_gprn()

CUH2_CU_ATOMS = 216
CUH2_TOTAL_ATOMS = 218
CUH2_H_PRODUCT_Z_SHIFT = 0.05
CUH2_SMOKE_INTERMEDIATE_IMAGES = 2
CUH2_SMOKE_MAX_ITERATIONS = 1


def _gprn_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("HDF5_DISABLE_VERSION_CHECK", "1")
    return env


# Standard CON v1 frame (Hermes / nebmmf style):
#   1-2: free-form header
#   3:   cell a, b, c
#   4:   cell alpha, beta, gamma
#   5-6: more header
#   7:   number of element components
#   8:   per-component atom counts
#   9:   per-component masses
#   then per-component: element symbol, "Coordinates of Component N",
#        atom lines "x y z fixed_flag atom_index"
def _frame(x3: float) -> str:
    return (
        "Smoke header line 1\n"
        "Smoke header line 2\n"
        "20.000000   20.000000   20.000000\n"
        "90.000000   90.000000   90.000000\n"
        "header3\n"
        "header4\n"
        "1\n"
        "3\n"
        "20.180\n"
        "Ne\n"
        "Coordinates of Component 1\n"
        "10.0000000 10.0000000 10.0000000 0 0\n"
        "12.0000000 10.0000000 10.0000000 0 1\n"
        f"{x3:.7f} 10.0000000 10.0000000 0 2\n"
    )


def _write_endpoints(tmp_path: Path) -> tuple[Path, Path]:
    reactant = tmp_path / "reactant.con"
    product = tmp_path / "product.con"
    reactant.write_text(_frame(14.0))
    product.write_text(_frame(14.5))
    return reactant, product


def _cuh2_frame(h_shift_z: float) -> str:
    repo = Path(__file__).resolve().parents[2]
    coords_path = repo / "tests" / "reference" / "gpr" / "potentials" / "InputRCuH2.dat"
    coords = [
        tuple(float(field) for field in line.split())
        for line in coords_path.read_text().splitlines()
        if line.strip()
    ]
    assert len(coords) == CUH2_TOTAL_ATOMS

    lines = [
        "CuH2 readcon smoke reactant",
        "Cu slab fixed, H2 moving",
        "15.3456000000000   21.7020000000000   100.0000000000000",
        "90.000000   90.000000   90.000000",
        "header3",
        "header4",
        "2",
        f"{CUH2_CU_ATOMS} {CUH2_TOTAL_ATOMS - CUH2_CU_ATOMS}",
        "63.546 1.008",
        "Cu",
        "Coordinates of Component 1",
    ]
    for atom_id, xyz in enumerate(coords[:CUH2_CU_ATOMS]):
        lines.append(f"{xyz[0]:.15f} {xyz[1]:.15f} {xyz[2]:.15f} 1 {atom_id}")
    lines.extend(["H", "Coordinates of Component 2"])
    for atom_id, xyz in enumerate(coords[CUH2_CU_ATOMS:], start=CUH2_CU_ATOMS):
        lines.append(
            f"{xyz[0]:.15f} {xyz[1]:.15f} {xyz[2] + h_shift_z:.15f} 0 {atom_id}"
        )
    return "\n".join(lines) + "\n"


def _write_cuh2_endpoints(tmp_path: Path) -> tuple[Path, Path]:
    reactant = tmp_path / "cuh2_reactant.con"
    product = tmp_path / "cuh2_product.con"
    reactant.write_text(_cuh2_frame(0.0))
    product.write_text(_cuh2_frame(CUH2_H_PRODUCT_Z_SHIFT))
    return reactant, product


def _run_gprn(
    tmp_path: Path,
    extra_args: list[str],
    *,
    timeout: int = 120,
    max_iterations: str = "5",
) -> tuple[subprocess.CompletedProcess, Path]:
    reactant, product = _write_endpoints(tmp_path)
    out_h5 = tmp_path / "gpr_neb_out.h5"
    cmd = [
        str(GPRN),
        "--reactant",
        str(reactant),
        "--product",
        str(product),
        "--nimages",
        "5",
        "--potential",
        "lj",
        "--max-iterations",
        max_iterations,
        "--converged-force",
        "1.0",
        "--output",
        str(out_h5),
        *extra_args,
    ]
    proc = subprocess.run(
        cmd,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_gprn_env(),
    )
    return proc, out_h5


def _assert_clean_exit(proc: subprocess.CompletedProcess, out_h5: Path) -> None:
    # Exit codes: 0 (converged) or 2 (not converged but ran cleanly).
    # The smoke test accepts both; we only fail on segfault / SIGABRT
    # / missing CLI arg / similar.
    assert proc.returncode in (0, 2), (
        f"gprn failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "Elapsed time" in proc.stdout
    assert "Barrier energy" in proc.stdout
    if "(WITH_HDF5 not set; no .h5 output)" in proc.stdout:
        assert not out_h5.exists()
    else:
        assert out_h5.exists() and out_h5.stat().st_size > 0


def _oracle_call_breakdown(stdout: str) -> tuple[int, int, int, int]:
    match = re.search(
        r"Oracle calls \(to convergence\): (\d+)"
        r"\s+\(endpoints=(\d+), initial=(\d+), outer=(\d+),",
        stdout,
    )
    assert match is not None, stdout
    return tuple(int(value) for value in match.groups())


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_lj_chain_smoke_standard(tmp_path: Path) -> None:
    """Legacy Standard-mode smoke: oracle-eval every image every iter.

    Verifies the legacy code path still runs (no GP allocation, no
    layered-chain dispatch) -- the GP_AIE branch must not regress this.
    """
    proc, out_h5 = _run_gprn(tmp_path, ["--nebmode", "standard"])
    _assert_clean_exit(proc, out_h5)


# A real librgsaddle with the path seeds (C ABI minor 71 or later).
RGSADDLE_SEED_LIBRARY = os.environ.get("GPR_TEST_RGSADDLE_SEED_LIBRARY")
SEED_FLAGS = [
    ["--idpp", "true", "--sidpp", "false"],
    ["--idpp", "true", "--sidpp", "true"],
    ["--idpp", "true", "--sidpp", "true", "--sidpp-geodesic", "true"],
]


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
@pytest.mark.parametrize("seed", SEED_FLAGS)
def test_gprn_seed_engine_is_internal_without_a_runtime(
    tmp_path: Path, seed: list[str]
) -> None:
    proc, out_h5 = _run_gprn(tmp_path, ["--nebmode", "standard", *seed])
    _assert_clean_exit(proc, out_h5)
    assert "[startup] path_seed engine=internal" in proc.stdout


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
@pytest.mark.skipif(
    not RGSADDLE_SEED_LIBRARY,
    reason="GPR_TEST_RGSADDLE_SEED_LIBRARY names no librgsaddle",
)
@pytest.mark.parametrize("seed", SEED_FLAGS)
def test_gprn_takes_the_seed_from_a_loaded_rgsaddle(
    tmp_path: Path, seed: list[str]
) -> None:
    proc, out_h5 = _run_gprn(
        tmp_path,
        ["--nebmode", "standard", "--rgsaddle-library", RGSADDLE_SEED_LIBRARY, *seed],
    )
    _assert_clean_exit(proc, out_h5)
    assert "[startup] path_seed engine=rgsaddle" in proc.stdout


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_lj_chain_standard_linear_no_climb(tmp_path: Path) -> None:
    """Standard NEB with linear initialization and no climbing image."""
    proc, out_h5 = _run_gprn(
        tmp_path,
        [
            "--nebmode",
            "standard",
            "--idpp",
            "false",
            "--climbing-image",
            "false",
        ],
    )
    _assert_clean_exit(proc, out_h5)


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_cuh2_standard_geodesic_sidpp_with_fixed_surface(
    tmp_path: Path,
) -> None:
    """CuH2 smoke through readcon-core fixed flags and geodesic SIDPP."""
    reactant, product = _write_cuh2_endpoints(tmp_path)
    out_h5 = tmp_path / "cuh2_neb_out.h5"
    cmd = [
        str(GPRN),
        "--reactant",
        str(reactant),
        "--product",
        str(product),
        "--nimages",
        str(CUH2_SMOKE_INTERMEDIATE_IMAGES),
        "--potential",
        "cuh2",
        "--nebmode",
        "standard",
        "--max-iterations",
        str(CUH2_SMOKE_MAX_ITERATIONS),
        "--climbing-image",
        "false",
        "--endpoint-assign",
        "false",
        "--idpp",
        "true",
        "--sidpp",
        "true",
        "--sidpp-geodesic",
        "true",
        "--output",
        str(out_h5),
    ]
    proc = subprocess.run(
        cmd, cwd=tmp_path, capture_output=True, text=True, timeout=120, env=_gprn_env()
    )
    _assert_clean_exit(proc, out_h5)


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_gp_oie_default_does_not_seed_full_chain(tmp_path: Path) -> None:
    proc, out_h5 = _run_gprn(
        tmp_path,
        [
            "--nebmode",
            "gp_oie",
            "--uncertainty-mode",
            "map",
            "--max-iterations",
            "0",
        ],
        timeout=120,
    )
    _assert_clean_exit(proc, out_h5)

    total, endpoints, initial, outer = _oracle_call_breakdown(proc.stdout)
    assert (total, endpoints, initial, outer) == (2, 2, 0, 0)


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_gp_oie_can_seed_full_chain_explicitly(tmp_path: Path) -> None:
    proc, out_h5 = _run_gprn(
        tmp_path,
        [
            "--nebmode",
            "gp_oie",
            "--uncertainty-mode",
            "map",
            "--max-iterations",
            "0",
            "--seed-full-chain",
            "true",
        ],
        timeout=120,
    )
    _assert_clean_exit(proc, out_h5)

    total, endpoints, initial, outer = _oracle_call_breakdown(proc.stdout)
    assert (total, endpoints, initial, outer) == (7, 2, 5, 0)


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
@pytest.mark.parametrize("nebmode", ["gp_oie", "standard", "gp_local"])
def test_gprn_max_iterations_zero_setup_only_exits_zero(
    tmp_path: Path, nebmode: str
) -> None:
    """--max-iterations 0 builds the band without relaxing and exits 0."""
    con_out = tmp_path / "band.con"
    proc, _ = _run_gprn(
        tmp_path,
        [
            "--nebmode",
            nebmode,
            "--idpp",
            "true",
            "--gp-observation-archive",
            "off",
            "--write-con",
            str(con_out),
        ],
        timeout=120,
        max_iterations="0",
    )
    assert proc.returncode == 0, (
        "expected exit 0 for --max-iterations 0:\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert (
        "setup only (max-iterations 0): band built, not relaxed" in proc.stdout
    ), proc.stdout
    assert "Converged: no" not in proc.stdout, proc.stdout
    assert "Converged: yes" not in proc.stdout, proc.stdout
    assert con_out.exists() and con_out.stat().st_size > 0
    assert "Endpoint connectivity: skipped" in proc.stdout, proc.stdout
    assert "\nIRC time: 0s\n" in proc.stdout, proc.stdout
    assert not list(tmp_path.rglob("irc_certificate.txt"))
    saddle_oracled = "Saddle oracled: yes" in proc.stdout
    assert saddle_oracled or "Saddle oracled: no" in proc.stdout, proc.stdout
    assert (
        "setup only; saddle image not evaluated" in proc.stdout
    ) == (not saddle_oracled), proc.stdout
    breakdown = re.search(
        r"\(endpoints=(\d+), initial=(\d+), outer=(\d+), dimer=(\d+), "
        r"certificate=(\d+), transition=(\d+)\)",
        proc.stdout,
    )
    assert breakdown, proc.stdout
    endpoints, initial, outer, dimer, certificate, transition = map(
        int, breakdown.groups()
    )
    assert (outer, dimer, certificate, transition) == (0, 0, 0, 0), proc.stdout
    total = re.search(r"\nOracle calls: (\d+)  \(neb=", proc.stdout)
    assert total and int(total.group(1)) == endpoints + initial, proc.stdout


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_negative_max_iterations_is_rejected(tmp_path: Path) -> None:
    proc, _ = _run_gprn(tmp_path, [], timeout=60, max_iterations="-1")
    assert proc.returncode == 1, (proc.stdout, proc.stderr)
    assert "--max-iterations must be nonnegative" in proc.stderr, proc.stderr


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_nonzero_max_iterations_unconverged_exits_two(
    tmp_path: Path,
) -> None:
    """A nonzero --max-iterations run that fails to converge still exits 2."""
    reactant, product = _write_endpoints(tmp_path)
    out_h5 = tmp_path / "gpr_neb_out.h5"
    cmd = [
        str(GPRN),
        "--reactant",
        str(reactant),
        "--product",
        str(product),
        "--nimages",
        "5",
        "--potential",
        "lj",
        "--nebmode",
        "gp_oie",
        "--max-iterations",
        "1",
        "--converged-force",
        "1e-9",
        "--gp-observation-archive",
        "off",
        "--output",
        str(out_h5),
    ]
    proc = subprocess.run(
        cmd,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        env=_gprn_env(),
    )
    assert proc.returncode == 2, (
        "expected exit 2 for unconverged nonzero run:\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "Converged: no" in proc.stdout, proc.stdout
    assert (
        "setup only (max-iterations 0): band built, not relaxed"
        not in proc.stdout
    ), proc.stdout
    # The IRC certificate walks from a converged saddle. An unconverged
    # search has none, so the walk and its measured Hessian must not start.
    assert (
        "IRC certificate skipped: the search did not converge" in proc.stdout
    ), proc.stdout
    assert "\nIRC time: 0s\n" in proc.stdout, proc.stdout
    assert not list(tmp_path.rglob("irc_certificate.txt"))


def _seeded_band(tmp_path: Path, name: str, flags: list[str]) -> str:
    """Coordinates of the band built by --max-iterations 0 with ``flags``."""
    run_dir = tmp_path / name
    run_dir.mkdir()
    con = run_dir / "band.con"
    proc, _ = _run_gprn(
        run_dir,
        ["--irc-certificate", "false", "--write-con", str(con), *flags],
        max_iterations="0",
    )
    assert proc.returncode == 0, (
        f"{name}: expected exit 0 for a setup-only run:\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    # Coordinate rows only: five numeric columns. Header lines carry
    # energies and run metadata that differ between runs.
    rows = [
        line
        for line in con.read_text().splitlines()
        if len(line.split()) == 5 and line.lstrip()[0] in "-0123456789"
    ]
    assert rows, con.read_text()
    return "\n".join(rows)


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_each_seeding_flag_selects_its_initializer(tmp_path: Path) -> None:
    """--sidpp and --sidpp-geodesic seed the band without --idpp true.

    The band builder gates every IDPP variant on one flag. --sidpp true
    alone, and --sidpp-geodesic true alone, used to leave the band at the
    linear interpolation, so a large rotation started with atoms driven
    through each other.
    """
    linear = _seeded_band(tmp_path, "linear", [])
    explicit_linear = _seeded_band(
        tmp_path, "explicit-linear", ["--idpp", "false", "--sidpp", "false"]
    )
    sidpp = _seeded_band(tmp_path, "sidpp", ["--sidpp", "true"])
    sidpp_gated = _seeded_band(
        tmp_path, "sidpp-gated", ["--idpp", "true", "--sidpp", "true"]
    )
    default_variant = _seeded_band(tmp_path, "idpp-default", ["--idpp", "true"])
    classic = _seeded_band(
        tmp_path, "classic", ["--idpp", "true", "--sidpp", "false"]
    )
    geodesic = _seeded_band(tmp_path, "geodesic", ["--sidpp-geodesic", "true"])
    geodesic_gated = _seeded_band(
        tmp_path,
        "geodesic-gated",
        ["--idpp", "true", "--sidpp", "true", "--sidpp-geodesic", "true"],
    )

    assert explicit_linear == linear
    # Each flag alone is the same request as the fully spelled one.
    assert sidpp == sidpp_gated
    assert geodesic == geodesic_gated
    # --idpp true with no --sidpp keeps the sequential variant.
    assert default_variant == sidpp_gated
    # And the selected initializer is not the linear interpolation.
    assert sidpp != linear
    assert geodesic != linear
    # Classic IDPP leaves this collinear three-atom chain on the linear
    # path, so it is told apart from the sequential variant instead.
    assert classic != sidpp


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_lj_chain_gp_oie_geodesic_sidpp(tmp_path: Path) -> None:
    proc, out_h5 = _run_gprn(
        tmp_path,
        [
            "--nebmode",
            "gp_oie",
            "--uncertainty-mode",
            "map",
            "--idpp",
            "true",
            "--sidpp",
            "true",
            "--sidpp-geodesic",
            "true",
        ],
        timeout=180,
        max_iterations="1",
    )
    _assert_clean_exit(proc, out_h5)


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_lj_chain_gp_aie_map(tmp_path: Path) -> None:
    """GP_AIE branch with MAP variance / mean.

    Exercises the new internal GP inner-relaxation loop. Worst-image
    selection falls back to max NEB-force on the GP-predicted forces
    (no calibrated variance estimator under MAP).
    """
    proc, out_h5 = _run_gprn(
        tmp_path,
        ["--nebmode", "gp_aie", "--uncertainty-mode", "map"],
        timeout=300,
    )
    _assert_clean_exit(proc, out_h5)


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_lj_chain_gp_aie_laplace_slice_psis_delta(tmp_path: Path) -> None:
    """GP_AIE + LAPLACE_SLICE + PSIS-Laplace + INLA-Delta variance.

    Exercises the deepest layered-chain arm: the calibrated INLA-Delta
    variance drives worst-image selection, and the per-fit PSIS-Laplace
    sampler replaces the doubling slice burst.
    """
    proc, out_h5 = _run_gprn(
        tmp_path,
        [
            "--nebmode",
            "gp_aie",
            "--uncertainty-mode",
            "laplace-slice",
            "--use-psis-laplace",
            "true",
            "--use-delta-method",
            "true",
        ],
        timeout=300,
    )
    _assert_clean_exit(proc, out_h5)


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_lj_chain_gp_aie_rff(tmp_path: Path) -> None:
    """GP_AIE + LAPLACE_SLICE + RFF layered predict path (D_rff = 256).

    The RFF model replaces the cheap-mean MAP cross-cov + matvec on
    each per-image GP predict; INLA-Delta variance is unchanged.
    """
    proc, out_h5 = _run_gprn(
        tmp_path,
        [
            "--nebmode",
            "gp_aie",
            "--uncertainty-mode",
            "laplace-slice",
            "--rff-features",
            "256",
        ],
        timeout=300,
    )
    _assert_clean_exit(proc, out_h5)


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_help_when_missing_args() -> None:
    """gprn without --reactant prints usage + exits non-zero."""
    proc = subprocess.run(
        [str(GPRN)], capture_output=True, text=True, timeout=10, env=_gprn_env()
    )
    assert proc.returncode != 0
    assert "Usage: gprn" in (proc.stderr + proc.stdout)
