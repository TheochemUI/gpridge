# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""ASE-optimizer-style observers for the GP drivers.

:class:`~gpr_optim.neb.GPNEB` and :class:`~gpr_optim.dimer.GPDimer` run
their whole outer loop in C++, so there is no Python step at which an
ASE ``Optimizer`` would call its observers. The one Python event the
loop has is the oracle evaluation: every true energy and force call
passes through the calculator bridge in :mod:`gpr_optim.ase_bridge`.
The drivers therefore count one *step* per oracle call, and
``attach``, ``logfile`` and ``trajectory`` act on those steps the way
they act on optimizer steps in ASE:

- ``attach(function, interval=1, *args, **kwargs)`` calls
  ``function(*args, **kwargs)`` after every ``interval``-th oracle call;
- ``logfile`` receives one line per oracle call (``"-"`` is stdout);
- ``trajectory`` receives the evaluated geometry with its energy and
  forces: a path ending in ``.con`` is written with readcon, one frame per
  oracle call, readable by readcon, eOn and the drivers; another path opens
  an ASE trajectory; an object with ``write`` is used as is.

GP-predicted geometries are never reported: they cost no oracle call and
are not ground truth.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Callable, List, Optional, Tuple

import numpy as np


class ConTrajectoryWriter:
    """Append evaluated geometries to a ``.con`` file through readcon.

    Each ``write`` adds one frame with the positions, the cell, the fixed
    flags, the energy and the forces of an ``Atoms`` whose calculator holds
    them, and flushes it, so the file is complete after every call.
    """

    def __init__(self, path: str):
        import readcon

        self._readcon = readcon
        self.path = path
        self._handle = open(path, "w")

    def write(self, atoms: Any) -> None:
        frame = self._readcon.ConFrame.from_ase(atoms)
        if atoms.calc is not None:
            frame.set_energy(float(atoms.get_potential_energy()))
        self._handle.write(self._readcon.write_con_string([frame]))
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


class OracleObservers:
    """Observer list, log and trajectory driven by oracle evaluations.

    Parameters
    ----------
    name : str
        Label written at the start of each log line.
    logfile : str, file-like or None
        ``"-"`` writes to stdout, a string opens that path for writing,
        an object with ``write`` is used as is, ``None`` disables logging.
    trajectory : str, path, writer or None
        A path ending in ``.con`` opens a readcon trajectory; another path
        opens an ASE trajectory; an object with ``write`` is used as is.
    """

    def __init__(self, name: str, logfile: Any = None, trajectory: Any = None):
        self.name = str(name)
        self.nsteps = 0
        self.observers: List[Tuple[Callable[..., Any], int, tuple, dict, bool]] = []
        self.last_atoms: Any = None
        self._owned: List[Any] = []
        self.logfile = self._open_log(logfile)
        self.trajectory = self._open_trajectory(trajectory)
        self._header_written = False

    def _open_log(self, logfile: Any):
        if logfile is None:
            return None
        if logfile == "-":
            return sys.stdout
        if isinstance(logfile, str):
            handle = open(logfile, "w")
            self._owned.append(handle)
            return handle
        return logfile

    def _open_trajectory(self, trajectory: Any):
        if trajectory is None:
            return None
        if isinstance(trajectory, os.PathLike):
            trajectory = os.fspath(trajectory)
        if isinstance(trajectory, str) and trajectory.endswith(".con"):
            handle = ConTrajectoryWriter(trajectory)
            self._owned.append(handle)
            return handle
        if isinstance(trajectory, str):
            from ase.io import Trajectory

            handle = Trajectory(trajectory, "w")
            self._owned.append(handle)
            return handle
        return trajectory

    def attach(
        self, function: Callable[..., Any], interval: int = 1, *args, **kwargs
    ) -> None:
        """Call ``function(*args, **kwargs)`` every ``interval`` oracle calls.

        As in ASE, an object with a ``write`` method (an open
        ``Trajectory``) may stand in for the function. Its ``write`` is
        called with the evaluated ``Atoms`` (energy and forces attached)
        followed by ``args``, because the drivers do not move the caller's
        ``Atoms`` during a run. Plain callables read the same geometry
        from :attr:`last_atoms`.
        """
        interval = int(interval)
        if interval < 1:
            raise ValueError(f"interval must be at least 1, got {interval}")
        if callable(function):
            self.observers.append((function, interval, args, kwargs, False))
            return
        if not hasattr(function, "write"):
            raise TypeError("attach needs a callable or an object with write()")
        self.observers.append((function.write, interval, args, kwargs, True))

    def notify(self, atoms: Any, energy: float, forces: np.ndarray) -> None:
        """Record one oracle evaluation of ``atoms``."""
        self.nsteps += 1
        snapshot = _snapshot(atoms, energy, forces)
        self.last_atoms = snapshot
        if self.logfile is not None:
            self._log(energy, forces)
        if self.trajectory is not None:
            self.trajectory.write(snapshot)
        for function, interval, args, kwargs, pass_atoms in self.observers:
            if self.nsteps % interval:
                continue
            if pass_atoms:
                function(snapshot, *args, **kwargs)
            else:
                function(*args, **kwargs)

    def _log(self, energy: float, forces: np.ndarray) -> None:
        if not self._header_written:
            self.logfile.write(
                f"{'':{len(self.name)}s} {'Call':>5s} {'Time':>8s} "
                f"{'Energy':>15s} {'fmax':>12s}\n"
            )
            self._header_written = True
        fmax = float(np.sqrt((np.asarray(forces) ** 2).sum(axis=1)).max())
        stamp = time.strftime("%H:%M:%S", time.localtime())
        self.logfile.write(
            f"{self.name}: {self.nsteps:5d} {stamp} {float(energy):15.6f} "
            f"{fmax:12.4f}\n"
        )
        self.logfile.flush()

    def close(self) -> None:
        """Close the log and trajectory this object opened itself."""
        while self._owned:
            self._owned.pop().close()


def _snapshot(atoms: Any, energy: float, forces: np.ndarray):
    """Copy of ``atoms`` whose calculator holds only this evaluation."""
    from ase.calculators.singlepoint import SinglePointCalculator

    frozen = atoms.copy()
    frozen.calc = SinglePointCalculator(
        frozen,
        energy=float(energy),
        forces=np.array(forces, dtype=np.float64).reshape(len(frozen), 3),
    )
    return frozen


class ObservableDriver:
    """``attach`` / ``logfile`` / ``trajectory`` surface for a GP driver.

    Subclasses call ``_init_observers`` in ``__init__`` and pass
    :attr:`observers` to the calculator bridge.
    """

    observers: OracleObservers

    def _init_observers(self, name: str, logfile: Any, trajectory: Any) -> None:
        self.observers = OracleObservers(name, logfile=logfile, trajectory=trajectory)

    @property
    def nsteps(self) -> int:
        """Oracle evaluations recorded since construction."""
        return self.observers.nsteps

    @property
    def last_atoms(self):
        """The most recent oracle-evaluated geometry, or ``None``."""
        return self.observers.last_atoms

    def attach(
        self, function: Callable[..., Any], interval: int = 1, *args, **kwargs
    ) -> None:
        """Attach an observer; see :meth:`OracleObservers.attach`."""
        self.observers.attach(function, interval, *args, **kwargs)

    def close(self) -> None:
        """Close a log or trajectory the driver opened from a path."""
        self.observers.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc: Optional[Any]) -> None:
        self.close()
