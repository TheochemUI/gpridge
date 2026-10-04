"""The same gprn search must make the same discrete decisions at every rank count.

A gp_oie search on a small Lennard-Jones cluster runs under mpirun at 1, 2 and
4 ranks. The oracle call count with its breakdown, the barrier energy and the
final band geometry must agree: the linear algebra behind the surrogate may
not change the search path with the number of ranks.

Skipped when the gprn binary or MPI is missing.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from test_gprn_smoke import GPRN, _gprn_env

MPIRUN = shutil.which("mpirun") or shutil.which("mpiexec")
RANKS = (1, 2, 4)


def _cluster(displaced: bool) -> list[tuple[float, float, float]]:
    """Pentagonal bipyramid of 7 atoms; the product moves one cap atom."""
    r = 2.9
    ring = [
        (
            10.0 + r * math.cos(2.0 * math.pi * k / 5.0),
            10.0 + r * math.sin(2.0 * math.pi * k / 5.0),
            10.0,
        )
        for k in range(5)
    ]
    top = (10.0, 10.0, 10.0 + 2.4)
    bottom = (10.0, 10.0, 10.0 - 2.4)
    if displaced:
        bottom = (10.0 + 1.9, 10.0 + 1.0, 10.0 - 2.3)
    return [*ring, top, bottom]


def _frame(atoms: list[tuple[float, float, float]]) -> str:
    lines = [
        "rank invariance fixture",
        "Lennard-Jones heptamer",
        "20.000000   20.000000   20.000000",
        "90.000000   90.000000   90.000000",
        "header3",
        "header4",
        "1",
        str(len(atoms)),
        "20.180",
        "Ne",
        "Coordinates of Component 1",
    ]
    for index, (x, y, z) in enumerate(atoms):
        lines.append(f"{x:.9f} {y:.9f} {z:.9f} 0 {index}")
    return "\n".join(lines) + "\n"


def _run(tmp_path: Path, ranks: int) -> tuple[str, str]:
    work = tmp_path / f"np{ranks}"
    work.mkdir()
    (work / "reactant.con").write_text(_frame(_cluster(False)))
    (work / "product.con").write_text(_frame(_cluster(True)))
    band = work / "band.con"
    cmd = [
        MPIRUN,
        "--oversubscribe",
        "-np",
        str(ranks),
        str(GPRN),
        "--reactant",
        str(work / "reactant.con"),
        "--product",
        str(work / "product.con"),
        "--nimages",
        "7",
        "--potential",
        "lj",
        "--nebmode",
        "gp_oie",
        "--max-iterations",
        "40",
        "--converged-force",
        "0.05",
        "--write-con",
        str(band),
    ]
    proc = subprocess.run(
        cmd, cwd=work, capture_output=True, text=True, timeout=600, env=_gprn_env()
    )
    assert proc.returncode in (0, 2), proc.stdout + proc.stderr
    return proc.stdout, band.read_text() if band.exists() else ""


def _decisions(stdout: str) -> dict[str, str]:
    calls = re.search(r"Oracle calls \(to convergence\): (\d+)\s+\(([^)]*)\)", stdout)
    barrier = re.search(r"Barrier energy[^\n]*", stdout)
    assert calls is not None, stdout
    assert barrier is not None, stdout
    return {
        "calls": calls.group(1),
        "breakdown": calls.group(2),
        "barrier": barrier.group(0),
    }


@pytest.mark.skipif(GPRN is None, reason="gprn binary not built")
@pytest.mark.skipif(MPIRUN is None, reason="mpirun not available")
def test_search_decisions_do_not_depend_on_rank_count(tmp_path: Path) -> None:
    results = {np_: _run(tmp_path, np_) for np_ in RANKS}
    reference_out, reference_band = results[RANKS[0]]
    reference = _decisions(reference_out)
    for np_ in RANKS[1:]:
        out, band = results[np_]
        assert _decisions(out) == reference, f"np={np_}\n{out}"
        assert band == reference_band, f"final band differs at np={np_}"
