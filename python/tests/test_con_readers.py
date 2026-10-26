"""Handwritten .con parsers must not treat the component-count line as an atom."""

import importlib.util
import sys
from pathlib import Path

import pytest
import readcon

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _two_component(path: Path) -> None:
    atoms = [readcon.Atom("Cu", 1.5, 0.25, 0.5, atom_id=i) for i in range(3)]
    atoms.append(readcon.Atom("H", 4.0, 0.0, 0.0, atom_id=3))
    atoms.append(readcon.Atom("H", 5.0, 0.0, 0.0, atom_id=4))
    frame = readcon.ConFrame(
        cell=[20.0, 21.0, 22.0], angles=[90.0, 90.0, 90.0], atoms=atoms
    )
    readcon.write_con(str(path), [frame])


def test_read_con_positions_ignores_the_count_header(tmp_path):
    path = tmp_path / "counts.con"
    _two_component(path)
    module = _load(
        "derive_tensor_skip_crossover",
        ROOT / "scripts" / "derive_tensor_skip_crossover.py",
    )
    positions = module.read_con_positions(path)
    assert positions.shape == (5, 3)
    assert positions[0, 0] == pytest.approx(1.5)
    assert not (
        positions[0, 0] == pytest.approx(3) and positions[0, 1] == pytest.approx(2)
    )


def test_parse_con_ignores_the_count_header(tmp_path):
    path = tmp_path / "counts.con"
    _two_component(path)
    module = _load(
        "route2_directional_rank_gate",
        ROOT / "scripts" / "route2_directional_rank_gate.py",
    )
    positions = module.parse_con(path)
    assert positions.shape == (5, 3)
    assert positions[0, 0] == pytest.approx(1.5)


def test_engine_parity_read_con_keeps_symbols(tmp_path):
    path = tmp_path / "counts.con"
    atoms = [
        readcon.Atom("C", 0.2, 0.0, 0.0, atom_id=0),
        readcon.Atom("H", 1.1, 0.0, 0.0, atom_id=1),
        readcon.Atom("H", 2.2, 0.0, 0.0, atom_id=2),
    ]
    readcon.write_con(
        str(path),
        [
            readcon.ConFrame(
                cell=[25.0, 25.0, 25.0], angles=[90.0, 90.0, 90.0], atoms=atoms
            )
        ],
    )
    module = _load(
        "engine_parity_skeleton",
        ROOT / "scripts" / "engine_parity_skeleton.py",
    )
    atomic_numbers, coordinates = module.read_con(path)
    assert atomic_numbers == [6, 1, 1]
    assert coordinates[:3] == pytest.approx([0.2, 0.0, 0.0])


def test_cuh2_read_con_counts_symbols(tmp_path):
    path = tmp_path / "cuh2.con"
    _two_component(path)
    module = _load(
        "cuh2_potential",
        ROOT / "bench" / "elja" / "examples" / "cuh2_step" / "cuh2_potential.py",
    )
    positions, n_cu, n_h, box = module._read_con(path)
    assert (n_cu, n_h) == (3, 2)
    assert positions.shape == (5, 3)
    assert positions[0, 0] == pytest.approx(1.5)
    assert list(box) == pytest.approx([20.0, 21.0, 22.0])
