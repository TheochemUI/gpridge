"""Default block rotation of a two-component .con, through the shipped script."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import readcon


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "scramble_con_blocks.py"


def _load():
    spec = importlib.util.spec_from_file_location("scramble_con_blocks", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_default_rotation_puts_second_component_first(tmp_path, monkeypatch):
    src = tmp_path / "in.con"
    dst = tmp_path / "out.con"
    # Counts line is `1 2`: one Cu, then two H. Coordinates stay off that header.
    atoms = [
        readcon.Atom("Cu", 0.25, 0.5, 0.75, atom_id=4, mass=63.546),
        readcon.Atom("H", 3.5, 4.5, 5.5, atom_id=5, mass=1.008),
        readcon.Atom("H", 6.5, 7.5, 8.5, atom_id=6, mass=1.008),
    ]
    frame = readcon.ConFrame(
        cell=[10.0, 11.0, 12.0],
        angles=[90.0, 90.0, 90.0],
        atoms=atoms,
    )
    readcon.write_con(str(src), [frame])
    assert "1 2" in src.read_text().splitlines()

    before = readcon.read_con(str(src))[0]
    second_component = before.atoms[1].symbol
    assert [atom.symbol for atom in before.atoms] == ["Cu", second_component, "H"]
    assert second_component == "H"

    module = _load()
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(src), str(dst)])
    module.main()

    after = readcon.read_con(str(dst))[0]
    assert len(after.atoms) == len(before.atoms)
    assert after.atoms[0].symbol == second_component
    count_header = (1.0, 2.0)
    before_by_id = {
        atom.atom_id: (atom.symbol, atom.x, atom.y, atom.z) for atom in before.atoms
    }
    for atom in after.atoms:
        assert (atom.x, atom.y) != count_header
        assert before_by_id[atom.atom_id] == (atom.symbol, atom.x, atom.y, atom.z)
