# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""ASE-optimizer-style attach / logfile / trajectory on the GP drivers."""

from __future__ import annotations

import io

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from ase.calculators.emt import EMT  # noqa: E402

from gpr_optim._observers import OracleObservers  # noqa: E402
from gpr_optim.ase_bridge import neb_oracle_from_calculator  # noqa: E402
from gpr_optim.dimer import GPDimer  # noqa: E402
from gpr_optim.gp import GaussianProcess  # noqa: E402
from gpr_optim.neb import GPNEB  # noqa: E402
from gpr_optim.session import GPNEBSession  # noqa: E402


def _cu2(bond=2.4):
    return Atoms("Cu2", positions=[[0, 0, 0], [bond, 0, 0]], cell=[12.0] * 3)


def _evaluate(observers, bond):
    atoms = _cu2(bond)
    atoms.calc = EMT()
    observers.notify(atoms, atoms.get_potential_energy(), atoms.get_forces())
    return atoms


def test_log_lines_follow_oracle_calls():
    log = io.StringIO()
    observers = OracleObservers("GPNEB", logfile=log)
    _evaluate(observers, 2.4)
    _evaluate(observers, 2.6)
    lines = log.getvalue().splitlines()
    assert lines[0].split() == ["Call", "Time", "Energy", "fmax"]
    assert [line.split()[:2] for line in lines[1:]] == [
        ["GPNEB:", "1"],
        ["GPNEB:", "2"],
    ]
    assert observers.nsteps == 2


def test_dash_logs_to_stdout(capsys):
    observers = OracleObservers("GPDimer", logfile="-")
    _evaluate(observers, 2.4)
    assert "GPDimer:     1" in capsys.readouterr().out


def test_paths_open_and_close_a_log_and_a_trajectory(tmp_path):
    readcon = pytest.importorskip("readcon")
    log = tmp_path / "oracle.log"
    traj = tmp_path / "oracle.traj"
    observers = OracleObservers("GPNEB", logfile=str(log), trajectory=str(traj))
    evaluated = [_evaluate(observers, bond) for bond in (2.3, 2.5, 2.7)]
    observers.close()
    observers.close()
    trajectory = readcon.ConTrajectory(str(traj), write_index=False)
    assert len(trajectory) == 3
    for frame, atoms in zip(trajectory, evaluated):
        back = frame.to_ase()
        np.testing.assert_allclose(back.positions, atoms.positions)
        assert frame.energy == pytest.approx(atoms.get_potential_energy())
        np.testing.assert_allclose(frame.forces_array(), atoms.get_forces())
    assert len(log.read_text().splitlines()) == 4


def test_a_con_path_writes_a_readcon_trajectory(tmp_path):
    readcon = pytest.importorskip("readcon")
    path = tmp_path / "oracle.con"
    observers = OracleObservers("GPNEB", trajectory=path)
    evaluated = [_evaluate(observers, bond) for bond in (2.3, 2.5, 2.7)]
    observers.close()
    frames = readcon.read_con(str(path))
    assert len(frames) == 3
    for frame, atoms in zip(frames, evaluated):
        back = frame.to_ase()
        np.testing.assert_allclose(back.positions, atoms.positions)
        assert frame.energy == pytest.approx(atoms.get_potential_energy())
        np.testing.assert_allclose(back.get_forces(), atoms.get_forces())


def test_an_open_trajectory_is_used_and_left_open(tmp_path):
    readcon = pytest.importorskip("readcon")
    from gpr_optim._observers import ConTrajectoryWriter

    path = tmp_path / "open.con"
    traj = ConTrajectoryWriter(str(path))
    observers = OracleObservers("GPNEB", trajectory=traj)
    evaluated = _evaluate(observers, 2.4)
    observers.close()
    extra = _cu2(3.0)
    extra.calc = EMT()
    traj.write(extra)
    traj.close()
    frames = readcon.read_con(str(path))
    assert len(frames) == 2
    assert frames[0].energy == pytest.approx(evaluated.get_potential_energy())
    np.testing.assert_allclose(frames[0].forces_array(), evaluated.get_forces())


def test_attach_honours_the_interval_and_arguments():
    seen = []
    observers = OracleObservers("GPNEB")
    observers.attach(seen.append, 2, "every-second")
    observers.attach(lambda tag="": seen.append(tag), tag="every")
    for bond in (2.3, 2.4, 2.5, 2.6):
        _evaluate(observers, bond)
    assert seen == ["every", "every-second", "every", "every", "every-second", "every"]
    assert observers.last_atoms.positions[1, 0] == pytest.approx(2.6)


def test_attach_accepts_a_writer_and_passes_the_evaluated_atoms():
    class Writer:
        def __init__(self):
            self.frames = []

        def write(self, atoms, label):
            self.frames.append((atoms.get_potential_energy(), label))

    writer = Writer()
    observers = OracleObservers("GPDimer")
    observers.attach(writer, 1, "x")
    atoms = _evaluate(observers, 2.4)
    assert writer.frames == [(pytest.approx(atoms.get_potential_energy()), "x")]


def test_attach_rejects_bad_observers():
    observers = OracleObservers("GPNEB")
    with pytest.raises(ValueError, match="at least 1"):
        observers.attach(print, 0)
    with pytest.raises(TypeError, match="callable or an object with write"):
        observers.attach(object())


def test_snapshot_does_not_alias_the_evaluated_atoms():
    observers = OracleObservers("GPNEB")
    atoms = _evaluate(observers, 2.4)
    atoms.positions[1, 0] = 9.0
    assert observers.last_atoms.positions[1, 0] == pytest.approx(2.4)


def test_bridge_reports_each_evaluation():
    observers = OracleObservers("GPNEB")
    template = _cu2()
    oracle = neb_oracle_from_calculator(template, EMT(), observers=observers)
    energy, gradient = oracle(_cu2(2.5).positions.reshape(-1))
    assert observers.nsteps == 1
    assert observers.last_atoms.get_potential_energy() == pytest.approx(energy)
    np.testing.assert_allclose(observers.last_atoms.get_forces().reshape(-1), -gradient)


def test_dimer_reports_oracle_calls_and_closes_its_files(tmp_path):
    log = tmp_path / "dimer.log"
    gp = GaussianProcess(uncertainty="map")
    calls = []
    with GPDimer(_cu2(), oracle=EMT(), gp=gp, logfile=str(log), verbose=False) as d:
        d.attach(lambda: calls.append(d.last_atoms.get_potential_energy()))
        assert d.nsteps == 0 and d.last_atoms is None
        d.run(fmax=0.05, steps=3)
    assert d.nsteps == len(calls) == gp.n_observations > 0
    assert len(log.read_text().splitlines()) == d.nsteps + 1


def _images():
    return [_cu2(2.4), _cu2(2.6), _cu2(2.8)]


def test_neb_shares_the_session_observers_through_its_constructors(tmp_path):
    gp = GaussianProcess(uncertainty="map")
    log = io.StringIO()
    neb = GPNEB.from_endpoints(
        _cu2(2.4),
        _cu2(2.8),
        1,
        oracle=EMT(),
        gp=gp,
        path_method="linear",
        logfile=log,
    )
    assert neb.observers is neb._session.observers
    assert neb.observers.logfile is log

    session = GPNEBSession(_images(), oracle=EMT(), gp=gp, logfile=log)
    assert session.to_gpneb().observers is session.observers


def test_neb_reports_oracle_calls(tmp_path):
    readcon = pytest.importorskip("readcon")
    traj = tmp_path / "neb.con"
    gp = GaussianProcess(uncertainty="map")
    with GPNEB(
        _images(), oracle=EMT(), gp=gp, verbose=False, trajectory=str(traj)
    ) as neb:
        neb.run(fmax=0.5, steps=2)
    assert neb.nsteps == gp.n_observations > 0
    frames = readcon.read_con(str(traj))
    assert len(frames) == neb.nsteps
    assert frames[0].energy is not None
    assert frames[0].forces_array() is not None
