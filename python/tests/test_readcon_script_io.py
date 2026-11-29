# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Round trips for the script and benchmark paths that left ASE I/O."""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path

# scripts/inspect_neb_band.py imports click; the "test" extra provides it, and
# a missing click fails this file instead of skipping its tests.
import click  # noqa: F401
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

readcon = pytest.importorskip("readcon")
ase = pytest.importorskip("ase")


def _require_chemfiles():
    """Skip when this readcon build has no chemfiles reader.

    ``pip install 'readcon[chemfiles]'`` provides it. A wheel test
    environment without that extra skips these cases instead of failing.
    """
    reader = getattr(readcon, "read_chemfiles", None)
    if reader is None:
        pytest.skip("readcon chemfiles extra is not installed")
    try:
        reader(__file__)
    except RuntimeError as exc:
        if "chemfiles" in str(exc).lower():
            pytest.skip("readcon chemfiles extra is not installed")
    except Exception:
        return

import con_io  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.calculators.emt import EMT  # noqa: E402


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _cu(bond=2.2):
    atoms = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [bond, 0.0, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )
    atoms.calc = EMT()
    atoms.get_potential_energy()
    atoms.get_forces()
    return atoms


def _assert_round_trip(frame, atoms):
    back = frame.to_ase()
    np.testing.assert_allclose(back.positions, atoms.positions)
    assert frame.energy == pytest.approx(atoms.get_potential_energy())
    np.testing.assert_allclose(frame.forces_array(), atoms.get_forces())
    assert back.get_chemical_symbols() == atoms.get_chemical_symbols()


def test_write_con_read_con_round_trips_a_known_force(tmp_path):
    force = np.array([[0.25, -0.5, 0.125], [-0.25, 0.5, -0.125]])
    atoms = [
        readcon.Atom("Cu", 0.0, 0.0, 0.0, atom_id=0, fx=force[0, 0], fy=force[0, 1], fz=force[0, 2]),
        readcon.Atom("H", 1.1, 0.0, 0.0, atom_id=1, fx=force[1, 0], fy=force[1, 1], fz=force[1, 2]),
    ]
    frame = readcon.ConFrame(cell=[10.0, 10.0, 10.0], angles=[90.0, 90.0, 90.0], atoms=atoms)
    frame.set_energy(-1.5)
    path = tmp_path / "known.con"
    readcon.write_con(str(path), [frame])
    restored = readcon.read_con(str(path))[0]
    np.testing.assert_allclose(restored.forces_array(), force)
    assert restored.energy == pytest.approx(-1.5)


def test_write_atoms_keeps_energy_and_forces(tmp_path):
    atoms = _cu()
    path = tmp_path / "frame.con"
    con_io.write_atoms(path, atoms)
    restored = con_io.read_atoms(path)
    assert restored.get_potential_energy() == pytest.approx(atoms.get_potential_energy())
    np.testing.assert_allclose(restored.get_forces(), atoms.get_forces())
    streamed = list(con_io.iter_frames(path))
    assert len(streamed) == 1
    _assert_round_trip(streamed[0], atoms)
    assert len(readcon.ConTrajectory(str(path), write_index=False)) == 1


def test_a_second_frame_appends_and_iter_con_reads_it(tmp_path):
    first, second = _cu(2.2), _cu(2.5)
    path = tmp_path / "two.con"
    con_io.write_atoms(path, first)
    con_io.write_atoms(path, second, append=True)
    frames = con_io.read_atoms(path, index=":")
    assert len(frames) == 2
    assert frames[1].get_potential_energy() == pytest.approx(second.get_potential_energy())
    nth = con_io.read_frame_atoms(path, 1)
    assert nth.get_potential_energy() == pytest.approx(second.get_potential_energy())
    np.testing.assert_allclose(nth.get_forces(), second.get_forces())


def test_xyz_round_trip_keeps_positions_and_later_energy(tmp_path):
    _require_chemfiles()
    xyz = tmp_path / "mol.xyz"
    xyz.write_text("2\nplain\nCu 0 0 0\nCu 2.2 0 0\n", encoding="utf-8")
    atoms = con_io.read_structure(xyz)
    assert atoms.get_chemical_symbols() == ["Cu", "Cu"]
    atoms.set_cell([12.0, 12.0, 12.0])
    atoms.calc = EMT()
    path = tmp_path / "mol.con"
    con_io.write_atoms(path, atoms)
    frame = readcon.read_con(str(path))[0]
    _assert_round_trip(frame, atoms)


def test_endpoint_corpus_selects_one_composition_and_keeps_forces(tmp_path):
    readcon_db = pytest.importorskip("readcon_db")
    del readcon_db
    directory = tmp_path / "01_hcn"
    directory.mkdir()
    for name, bond in (("reactant.con", 2.2), ("product.con", 2.6)):
        con_io.write_atoms(directory / name, _cu(bond))
    other = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    con_io.write_atoms(directory / "other.con", other)
    formula = readcon.read_con(str(directory / "reactant.con"))[0].composition_formula
    found = con_io.select_endpoint_frames(directory, formula=formula)
    names = sorted(path.name for path, _frame in found)
    assert names == ["product.con", "reactant.con"]
    by_name = {path.name: frame for path, frame in found}
    _assert_round_trip(by_name["reactant.con"], _cu(2.2))
    empty = tmp_path / "empty"
    empty.mkdir()
    assert con_io.select_endpoint_frames(empty) == []


def test_missing_readcon_format_is_registered_from_con_io(tmp_path):
    from ase.io.formats import ioformats

    saved = ioformats.pop("readcon-con", None)
    try:
        con_io.ensure_readcon_format()
        assert ioformats["readcon-con"].module_name == "con_io"
        atoms = _cu()
        path = tmp_path / "fallback.con"
        con_io.write_atoms(path, atoms)
        restored = con_io.read_atoms(path)
        assert restored.get_potential_energy() == pytest.approx(
            atoms.get_potential_energy()
        )
        np.testing.assert_allclose(restored.get_forces(), atoms.get_forces())
    finally:
        if saved is not None:
            ioformats["readcon-con"] = saved


def test_inspect_neb_band_writes_energy_and_gradient_forces(tmp_path):
    inspector = _load(ROOT / "scripts" / "inspect_neb_band.py", "inspect_neb_band")
    positions = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.1, 0.0, 0.0], [1.2, 0.0, 0.0]],
        ]
    )
    gradients = np.array(
        [
            [[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]],
            [[0.3, 0.1, 0.0], [-0.3, -0.1, 0.0]],
        ]
    )
    reference = tmp_path / "reactant.con"
    con_io.write_atoms(reference, _cu())
    band = inspector.NebBand(
        image_ids=[0, 1],
        positions=positions,
        gradients=gradients,
        energies=np.array([-1.5, -1.2]),
    )
    # The reference has two Cu atoms; the band does too.
    inspector.write_reports(band, tmp_path / "out", reference, True)
    frames = readcon.read_con(str(tmp_path / "out" / "band.con"))
    assert [frame.energy for frame in frames] == pytest.approx([-1.5, -1.2])
    # The stored column is the energy gradient. Forces are its negative.
    np.testing.assert_allclose(frames[1].forces_array(), -gradients[1])
    assert frames[1].neb_bead == 1
    assert [atom.symbol for atom in frames[0].atoms] == ["Cu", "Cu"]


def test_validate_saddle_load_geometry_reads_con(tmp_path):
    validator = _load(ROOT / "scripts" / "validate_saddle.py", "validate_saddle")
    atoms = _cu()
    path = tmp_path / "sp.con"
    con_io.write_atoms(path, atoms)
    loaded = validator.load_geometry(str(path))
    assert loaded.get_potential_energy() == pytest.approx(atoms.get_potential_energy())
    np.testing.assert_allclose(loaded.get_forces(), atoms.get_forces())


ZERO_BOX_CON = """Generated by ASE
preBox_header_2
0.000000    0.000000    0.000000
90.000000   90.000000   90.000000
postBox_header_1
postBox_header_2
2
1 1
1.008 15.999
H
Coordinates of Component 1
   0.0 0.0 0.0 0 0
O
Coordinates of Component 2
   0.97 0.0 0.0 0 1
"""


def test_a_zero_box_reads_as_non_periodic_on_every_path(tmp_path):
    path = tmp_path / "gas.con"
    path.write_text(ZERO_BOX_CON)
    from ase.io import read

    con_io.ensure_readcon_format()
    readers = {
        "read_structure": lambda: con_io.read_structure(path),
        "read_atoms": lambda: con_io.read_atoms(path),
        "read_atoms[:]": lambda: con_io.read_atoms(path, index=":")[0],
        "read_frame_atoms": lambda: con_io.read_frame_atoms(path),
        "read_frame_atoms[-1]": lambda: con_io.read_frame_atoms(path, -1),
        "ase.io.read": lambda: read(path, format="readcon-con"),
        "atoms_from_frame": lambda: con_io.atoms_from_frame(
            readcon.read_first_frame(str(path))
        ),
    }
    for name, reader in readers.items():
        atoms = reader()
        assert not atoms.pbc.any(), name
        np.testing.assert_allclose(atoms.positions[1], [0.97, 0, 0], err_msg=name)
    boxed = con_io.without_empty_periodic_axes(
        Atoms("H", cell=[[5, 0, 0], [0, 5, 0], [0, 0, 0]], pbc=True)
    )
    assert boxed.pbc.tolist() == [True, True, False]


def test_hermes_xyz_becomes_a_centered_con(tmp_path):
    _require_chemfiles()
    hermes = _load(
        ROOT / "bench" / "elja" / "workflow" / "scripts" / "make_hermes_inputs.py",
        "make_hermes_inputs",
    )
    archive = tmp_path / "sella.zip"
    xyz = "2\nplain\nCu 0 0 0\nH 1 0 0\n"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("sella_si/singlets/016.xyz", xyz)
    out = tmp_path / "pos.con"
    count = hermes.write_pos_con(archive, "singlet", "016", out)
    assert count == 2
    frame = readcon.read_con(str(out))[0]
    assert [atom.symbol for atom in frame.atoms] == ["Cu", "H"]
    assert frame.cell[0] == pytest.approx(25.0)


def test_h2h_endpoints_round_trip_baker_and_birkholz(tmp_path):
    _require_chemfiles()
    h2h = _load(ROOT / "bench" / "baselines" / "h2h_classic_uma.py", "h2h_classic_uma")
    label = tmp_path / "baker" / "01"
    label.mkdir(parents=True)
    reactant, product = _cu(2.2), _cu(2.6)
    con_io.write_atoms(label / "reactant.con", reactant)
    con_io.write_atoms(label / "product.con", product)
    cell = {
        "kind": "baker",
        "label": "01",
        "reactant": label / "reactant.con",
        "product": label / "product.con",
    }
    got_r, got_p, path_r, path_p = h2h._endpoints(cell, tmp_path / "scratch")
    assert path_r == cell["reactant"]
    assert got_r.get_potential_energy() == pytest.approx(reactant.get_potential_energy())
    np.testing.assert_allclose(got_p.get_forces(), product.get_forces())
    xyz = tmp_path / "initial.xyz"
    xyz.write_text(
        "2\n0 1\nCu 0 0 0\nCu 1 0 0\n2\n0 1\nCu 0 0 0\nCu 2 0 0\n",
        encoding="utf-8",
    )
    birk = {
        "kind": "birkholz",
        "label": "b",
        "xyz": xyz,
    }
    got_r, _got_p, reac, prod = h2h._endpoints(birk, tmp_path / "scratch2")
    stored = readcon.read_con(str(reac))[0]
    assert stored.cell[0] == pytest.approx(25.0)
    np.testing.assert_allclose(stored.xyz, got_r.positions)
    assert len(readcon.read_con(str(prod))[0].atoms) == 2


def test_baker_positions_come_from_con_trajectory(tmp_path):
    baker = _load(ROOT / "bench" / "baselines" / "baker_irc_rg.py", "baker_irc_rg")
    atoms = _cu()
    path = tmp_path / "reactant.con"
    con_io.write_atoms(path, atoms)
    np.testing.assert_allclose(baker.read_con_positions(path), atoms.positions)


def test_reference_xyz_readers_match_readcon(tmp_path):
    _require_chemfiles()
    look = _load(ROOT / "bench" / "elja" / "analysis" / "look.py", "elja_look")
    dump = _load(ROOT / "bench" / "elja" / "analysis" / "iradump.py", "elja_iradump")
    xyz = tmp_path / "ref.xyz"
    xyz.write_text("2\ncomment\nC 0.1 0.2 0.3\nH 1.0 0.0 0.0\n", encoding="utf-8")
    symbols, coords = look.xyz(str(xyz))
    assert symbols == ["C", "H"]
    assert coords[0] == pytest.approx((0.1, 0.2, 0.3))
    assert dump.refsyms(str(xyz)) == ["C", "H"]
    out = tmp_path / "found.con"
    dump.write_found(str(out), symbols, coords)
    frame = readcon.read_con(str(out))[0]
    assert [atom.symbol for atom in frame.atoms] == ["C", "H"]
    np.testing.assert_allclose(frame.xyz[0], coords[0])
