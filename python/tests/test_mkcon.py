import importlib.util
import sys
from pathlib import Path

import pytest
import readcon


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "bench" / "elja" / "analysis" / "mkcon.py"
N_CU = 216
N_H = 2


def load_module():
    spec = importlib.util.spec_from_file_location("mkcon", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _template_atoms():
    atoms = []
    for i in range(N_CU):
        atoms.append(
            readcon.Atom(
                symbol="Cu",
                x=216.0,
                y=2.0,
                z=0.0,
                fixed=[True, True, True],
                atom_id=i + 3,
                mass=63.546,
            )
        )
    for i in range(N_H):
        atoms.append(
            readcon.Atom(
                symbol="H",
                x=216.0,
                y=2.0,
                z=0.0,
                fixed=[False, False, i == 1],
                # After the Cu ids 3..218: a frame's ids are unique
                # (readcon spec CON-id.3).
                atom_id=N_CU + 3 + i,
                mass=1.008,
            )
        )
    return atoms


def test_apply_positions_replaces_coordinates_not_component_counts(tmp_path):
    # Counts 216 and 2 are the component header. The same numbers sit on
    # every template coordinate so a header read as an atom stays visible.
    module = load_module()
    atoms = _template_atoms()
    frame = readcon.ConFrame(
        cell=[20.0, 21.0, 22.0],
        angles=[90.0, 90.0, 90.0],
        atoms=atoms,
    )
    template = tmp_path / "template.con"
    out = tmp_path / "out.con"
    readcon.write_con(str(template), [frame])
    positions = [
        (float(i) + 0.5, float(i) + 0.25, float(i) + 0.125)
        for i in range(N_CU + N_H)
    ]

    module.apply_positions(template, positions, out)

    source = readcon.read_con(str(template))[0].atoms
    got = readcon.read_con(str(out))[0].atoms
    assert len(got) == N_CU + N_H
    for atom in got:
        assert atom.x not in (216.0, 2.0)
        assert atom.y not in (216.0, 2.0)
        assert atom.z not in (216.0, 2.0)
    for atom, xyz in zip(got, positions):
        assert (atom.x, atom.y, atom.z) == pytest.approx(xyz)
    assert [atom.symbol for atom in got] == [atom.symbol for atom in source]
    assert [atom.atom_id for atom in got] == [atom.atom_id for atom in source]
    assert [list(atom.fixed) for atom in got] == [list(atom.fixed) for atom in source]
    for before, after in zip(source, got):
        assert after.mass == pytest.approx(before.mass)
