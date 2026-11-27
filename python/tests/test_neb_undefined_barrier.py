"""A finished search with an undefined barrier is not an unrun search."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpr_optim.neb._driver import GPNEB


class _Frame:
    def __init__(self):
        self.metadata = {}
        self.role = ""

    @classmethod
    def from_ase(cls, _atoms):
        return cls()

    def set_energy(self, _value):
        return None

    def set_neb_bead(self, _index):
        return None

    def set_neb_band(self, _index):
        return None

    def set_string_metadata(self, key, value):
        if key == "role":
            self.role = value


class _Readcon:
    ConFrame = _Frame
    written = []

    @staticmethod
    def write_con(path, frames):
        Path(path).write_text(f"{len(frames)}\n")
        _Readcon.written.append(frames)


def _atoms():
    atoms = SimpleNamespace(
        pbc=SimpleNamespace(tolist=lambda: [False, False, False]),
        cell=SimpleNamespace(tolist=lambda: [[1.0, 0.0, 0.0]] * 3),
        info={},
    )
    atoms.copy = lambda: atoms
    return atoms


def _neb(*, barrier, stop_reason):
    neb = GPNEB.__new__(GPNEB)
    neb.images = [_atoms(), _atoms()]
    neb.gp = SimpleNamespace(chain=SimpleNamespace(label="map"))
    neb.barrier_eV = barrier
    neb.max_energy_image = -1
    neb.stop_reason = stop_reason
    neb.oracle_calls = 2
    neb.converged = False
    return neb


def test_undefined_barrier_is_distinct_from_a_search_that_has_not_run(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(sys.modules, "readcon", _Readcon)
    unrun = _neb(barrier=float("nan"), stop_reason="not_run")
    assert "<not yet run>" in repr(unrun)
    with pytest.raises(RuntimeError, match="before write_con"):
        unrun.write_con(tmp_path / "unrun.con")

    finished = _neb(barrier=float("nan"), stop_reason="iteration_budget")
    text = repr(finished)
    assert "<not yet run>" not in text
    assert "barrier_eV=nan" in text
    finished.write_con(tmp_path / "finished.con")
    assert (tmp_path / "finished.con").read_text() == "2\n"
