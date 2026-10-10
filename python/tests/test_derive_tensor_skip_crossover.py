"""read_con_positions returns atoms, not the atoms-per-type header."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import readcon

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "derive_tensor_skip_crossover.py"


def load_module():
    spec = importlib.util.spec_from_file_location(
        "derive_tensor_skip_crossover", SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_two_component_count_line_is_not_an_atom(tmp_path):
    n_cu = 216
    n_h = 2
    first = (0.25, 1.5, -3.0)
    atoms = []
    for i in range(n_cu):
        atoms.append(
            readcon.Atom(
                symbol="Cu",
                x=first[0] if i == 0 else float(i),
                y=first[1] if i == 0 else 0.1,
                z=first[2] if i == 0 else 0.2,
                atom_id=i,
                mass=63.546,
            )
        )
    for j in range(n_h):
        atoms.append(
            readcon.Atom(
                symbol="H",
                x=8.0 + j,
                y=4.0,
                z=5.0,
                atom_id=n_cu + j,
                mass=1.008,
            )
        )
    frame = readcon.ConFrame(
        cell=[20.0, 20.0, 20.0],
        angles=[90.0, 90.0, 90.0],
        atoms=atoms,
    )
    path = tmp_path / "two_component.con"
    readcon.write_con(str(path), [frame])
    assert any(
        line.split() == ["216", "2"] for line in path.read_text().splitlines()
    )

    pos = load_module().read_con_positions(path)
    assert pos.shape[0] == len(frame)
    assert pos.shape == (n_cu + n_h, 3)
    np.testing.assert_allclose(pos[0], first)
    assert not (pos[0, 0] == 216 and pos[0, 1] == 2)
