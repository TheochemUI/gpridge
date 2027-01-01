"""The same gprn and gprd searches must make the same decisions at every rank count.

A gp_oie band search on a small Lennard-Jones cluster and the built-in CuH2
dimer example run under mpirun at 1, 2 and 4 ranks. The oracle call counts, the barrier or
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
# Include non-power-of-two rank count (3) to catch MPI collective/reduction
# rounding drift that vanishes on power-of-two communicator trees.
RANKS = (1, 2, 3, 4)

# Each launched process writes its own standard output and exit status. A
# serial build run under the launcher is several independent programs sharing
# one pipe, and their reports interleave; the per-process files keep every
# report whole. Returning 0 to mpirun for expected non-converged exits (2)
# keeps Open MPI 5 / PRTE from aborting slower sibling serial ranks before they
# finish writing band.con while preserving each rank's exit code in rc.<rank>.
# A distributed build reports from its root process alone, so the files of
# the other processes carry no report and only the reporting ones count.
_PER_PROCESS = (
    "rank=${OMPI_COMM_WORLD_RANK:-${PMIX_RANK:-${PMI_RANK:-0}}}; "
    'work="$0/work.$rank"; '
    'mkdir -p "$work"; '
    'if [ -d "$PWD/input" ]; then ln -s "$PWD/input" "$work/input"; fi; '
    'cd "$work"; '
    '"$@" > "$0/stdout.$rank"; '
    "rc=$?; "
    'printf "%s\\n" "$rc" > "$0/rc.$rank"; '
    'if [ "$rc" -eq 0 ] || [ "$rc" -eq 2 ]; then exit 0; fi; '
    'exit "$rc"'
)


def _launch(
    ranks: int, argv: list[str], cwd: Path, outputs: Path, **run_kwargs
) -> tuple[subprocess.CompletedProcess[str], list[str], list[int]]:
    outputs.mkdir(parents=True, exist_ok=True)
    cmd = [
        MPIRUN,
        "--oversubscribe",
        "-np",
        str(ranks),
        "bash",
        "-c",
        _PER_PROCESS,
        str(outputs),
        *argv,
    ]
    proc = subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True, env=_gprn_env(), **run_kwargs
    )
    stdouts = [path.read_text() for path in sorted(outputs.glob("stdout.*"))]
    rcs = [int(path.read_text().strip()) for path in sorted(outputs.glob("rc.*"))]
    return proc, stdouts, rcs


def _reports(stdouts: list[str], marker: str) -> list[str]:
    reports = [out for out in stdouts if marker in out]
    assert reports, "\n".join(stdouts)
    return reports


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


def _run(tmp_path: Path, ranks: int) -> tuple[list[str], str]:
    work = tmp_path / f"np{ranks}"
    work.mkdir()
    (work / "reactant.con").write_text(_frame(_cluster(False)))
    (work / "product.con").write_text(_frame(_cluster(True)))
    band = Path("band.con")
    argv = [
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
    proc, stdouts, rcs = _launch(ranks, argv, work, work / "stdout", timeout=600)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert len(stdouts) == ranks, proc.stdout + proc.stderr
    assert len(rcs) == ranks, proc.stdout + proc.stderr
    assert all(rc in (0, 2) for rc in rcs), f"unexpected rank exit codes: {rcs}"
    assert len(set(rcs)) == 1, f"rank exit codes differ: {rcs}"
    reports = _reports(stdouts, "Oracle calls (to convergence)")
    bands = sorted((work / "stdout").glob("work.*/band.con"))
    assert len(bands) == len(reports), "each reporting process must write its band"
    reference_band = bands[0].read_text()
    for path in bands[1:]:
        assert path.read_text() == reference_band, f"independent bands differ: {path}"
    return reports, reference_band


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
    reference_outs, reference_band = results[RANKS[0]]
    reference = _decisions(reference_outs[0])
    for np_ in RANKS[1:]:
        outs, band = results[np_]
        for out in outs:
            assert _decisions(out) == reference, f"np={np_}\n{out}"
        assert band == reference_band, f"final band differs at np={np_}"


REPOSITORY = Path(__file__).resolve().parents[2]


def _run_dimer(tmp_path: Path, ranks: int) -> list[str]:
    """The built-in CuH2 dimer example (gprd without arguments, from the
    repository root where its input/ directory lives): 18 oracle calls in
    about a second, the same smoke run the build step performs."""
    proc, stdouts, rcs = _launch(
        ranks, [str(GPRD)], REPOSITORY, tmp_path / f"np{ranks}", timeout=600
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert len(stdouts) == ranks, proc.stdout + proc.stderr
    assert rcs == [0] * ranks, f"unexpected dimer rank exit codes: {rcs}"
    return _reports(stdouts, "Oracle calls (dimer total)")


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
    reference = _dimer_decisions(results[RANKS[0]][0])
    for np_ in RANKS[1:]:
        for out in results[np_]:
            assert _dimer_decisions(out) == reference, f"np={np_}\n{out}"
