"""_read_con on a .con whose component-count line is 216 Cu and 2 H."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cuh2_potential import _read_con  # noqa: E402

CELL = (15.3456, 21.702, 100.0)
N_CU = 216
N_H = 2


def _write_cuh2(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """One frame, exactly 216 Cu then 2 H. No extra atom line."""
    cu = np.empty((N_CU, 3), dtype=np.float64)
    cu[:, 0] = 0.6394
    cu[:, 1] = 0.9045
    cu[:, 2] = np.linspace(0.0, 2.15, N_CU, dtype=np.float64)
    hydrogen = np.array(
        [[8.6823, 9.9470, 4.7576], [7.9421, 9.9470, 4.7576]],
        dtype=np.float64,
    )
    lines = [
        "Random Number Seed",
        "0.0000 TIME",
        f"{CELL[0]:.6f}   {CELL[1]:.6f}   {CELL[2]:.6f}",
        "90.000000   90.000000   90.000000",
        "0 0",
        "0 0 0",
        "2",
        f"{N_CU} {N_H}",
        "63.546 1.00793",
        "Cu",
        "Coordinates of Component 1",
    ]
    for i, (x, y, z) in enumerate(cu):
        lines.append(f"  {x:.14f}   {y:.14f}   {z:.14f} 1    {i}")
    lines.append("H")
    lines.append("Coordinates of Component 2")
    for j, (x, y, z) in enumerate(hydrogen):
        lines.append(f"  {x:.14f}   {y:.14f}   {z:.14f} 0    {N_CU + j}")
    path.write_text("\n".join(lines) + "\n")
    return cu, hydrogen


def _coordinate_rows(text: str) -> int:
    n_rows = 0
    for line in text.splitlines():
        toks = line.split()
        if len(toks) < 5:
            continue
        try:
            float(toks[0])
            float(toks[1])
            float(toks[2])
            int(toks[3])
            int(toks[4])
        except ValueError:
            continue
        n_rows += 1
    return n_rows


def test_read_con_216_cu_2_h(tmp_path: Path) -> None:
    path = tmp_path / "cuh2.con"
    cu, hydrogen = _write_cuh2(path)
    text = path.read_text()
    assert "\n216 2\n" in text
    assert _coordinate_rows(text) == N_CU + N_H

    positions, n_cu, n_h, box = _read_con(path)

    assert n_cu == 216
    assert n_h == 2
    assert positions.shape == (218, 3)
    assert box.shape == (3,)
    np.testing.assert_allclose(positions[0], cu[0])
    assert positions[0, 0] != 216
    assert positions[0, 1] != 2
    np.testing.assert_allclose(positions[:N_CU], cu)
    np.testing.assert_allclose(positions[N_CU:], hydrogen)
    np.testing.assert_allclose(box, CELL)
