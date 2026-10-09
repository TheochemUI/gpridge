"""The same gprn and gprd searches must make the same decisions at every rank count.

A gp_oie band search and a GP dimer search on a small Lennard-Jones cluster
run under mpirun at 1, 2 and 4 ranks. The oracle call counts, the barrier or
saddle energy and the final geometry must agree to the bit: the linear
algebra behind the surrogate may not change the search path with the number
of ranks.

Skipped when the binaries or MPI are missing.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from test_gprn_smoke import GPRN, _gprn_env

MPIRUN = shutil.which("mpirun") or shutil.which("mpiexec")
RANKS = (1, 2, 4)


def _find_gprd() -> Path | None:
    requested = os.environ.get("GPRD_BIN")
    if requested:
        cand = Path(requested)
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
        raise AssertionError(f"GPRD_BIN is not executable: {cand}")
    if GPRN is not None:
        sibling = GPRN.parent / "gprd"
        if sibling.exists() and os.access(sibling, os.X_OK):
            return sibling
    on_path = shutil.which("gprd")
    return Path(on_path) if on_path else None


GPRD = _find_gprd()


def _cluster(
    displaced: bool, fraction: float = 1.0
) -> list[tuple[float, float, float]]:
    """Pentagonal bipyramid of 7 atoms; the product moves one cap atom.

    ``fraction`` interpolates the moving atom between the reactant (0) and
    the product (1) positions; the dimer starts part way along.
    """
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
        moved = (10.0 + 1.9, 10.0 + 1.0, 10.0 - 2.3)
        bottom = tuple(b + fraction * (m - b) for b, m in zip(bottom, moved))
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


def _run_dimer(tmp_path: Path, ranks: int) -> str:
    work = tmp_path / f"dimer-np{ranks}"
    work.mkdir()
    (work / "start.con").write_text(_frame(_cluster(True, 0.5)))
    cmd = [
        MPIRUN,
        "--oversubscribe",
        "-np",
        str(ranks),
        str(GPRD),
        "--pos",
        str(work / "start.con"),
        "--potential",
        "lj",
    ]
    proc = subprocess.run(
        cmd, cwd=work, capture_output=True, text=True, timeout=900, env=_gprn_env()
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def _dimer_decisions(stdout: str) -> dict[str, str]:
    calls = re.search(r"Oracle calls \(dimer total\): (\d+)", stdout)
    energy = re.search(r"Final midpoint energy \(eV\): (\S+)", stdout)
    coordinates = re.search(
        r"Final midpoint coordinates[^\n]*\n(.*?)End of final midpoint coordinates",
        stdout,
        re.S,
    )
    assert calls is not None, stdout
    assert energy is not None, stdout
    assert coordinates is not None, stdout
    return {
        "calls": calls.group(1),
        "energy": energy.group(1),
        "coordinates": coordinates.group(1),
    }


@pytest.mark.skipif(GPRD is None, reason="gprd binary not built")
@pytest.mark.skipif(MPIRUN is None, reason="mpirun not available")
def test_dimer_decisions_do_not_depend_on_rank_count(tmp_path: Path) -> None:
    results = {np_: _run_dimer(tmp_path, np_) for np_ in RANKS}
    reference = _dimer_decisions(results[RANKS[0]])
    for np_ in RANKS[1:]:
        assert _dimer_decisions(results[np_]) == reference, f"np={np_}\n{results[np_]}"
