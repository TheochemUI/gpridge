"""Smoke test for the gprn NEB chain driver.

Verifies the binary that ships with the build (build-scalapack-real/
gprn or build/gprn) parses two .con files and writes an HDF5 path
without dying. Uses a tiny LJ 3-atom fixture so the run finishes in
seconds even on a single rank.

Skipped when the gprn binary or .con fixtures are missing (e.g. on a
build that omitted -Dwith_tests=true or pre Stream A merge).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest


def _find_gprn() -> Path | None:
    repo = Path(__file__).resolve().parents[2]
    for cand in (
        repo / "build-scalapack-real" / "gprn",
        repo / "build" / "gprn",
        repo / "build-debug" / "gprn",
    ):
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    on_path = shutil.which("gprn")
    return Path(on_path) if on_path else None


GPRN = _find_gprn()


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_lj_chain_smoke(tmp_path: Path) -> None:
    """Two-bead LJ relaxation on a 3-atom chain, AIE mode.

    Reactant + product differ by a 0.5 A bond stretch on atom 2.
    The dimer-style displacement isn't relevant; gprn relaxes the
    chain against the LJ potential and writes the converged path
    plus a /summary group with barrier_eV and convergence info.
    """
    reactant = tmp_path / "reactant.con"
    product = tmp_path / "product.con"

    # Minimal CON file (spec v2): cell, angles, JSON metadata,
    # then two-line header + atom block.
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

    reactant.write_text(_frame(14.0))
    product.write_text(_frame(14.5))

    out_h5 = tmp_path / "gpr_neb_out.h5"
    cmd = [
        str(GPRN),
        "--reactant", str(reactant),
        "--product", str(product),
        "--nimages", "5",
        "--potential", "lj",
        "--nebmode", "standard",
        "--max-iterations", "10",
        "--converged-force", "1.0",
        "--output", str(out_h5),
    ]
    proc = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True,
                          timeout=120)
    # Exit codes: 0 (converged) or 2 (not converged but ran cleanly).
    # The smoke test accepts both; we only fail on segfault / SIGABRT
    # / missing CLI arg / similar.
    assert proc.returncode in (0, 2), (
        f"gprn failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "Elapsed time" in proc.stdout
    assert "Barrier energy" in proc.stdout
    assert out_h5.exists() and out_h5.stat().st_size > 0


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
def test_gprn_help_when_missing_args() -> None:
    """gprn without --reactant prints usage + exits non-zero."""
    proc = subprocess.run([str(GPRN)], capture_output=True, text=True,
                          timeout=10)
    assert proc.returncode != 0
    assert "Usage: gprn" in (proc.stderr + proc.stdout)
