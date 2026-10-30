# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""The installed package carries working native code.

The wheel workflow runs this file first. Nothing here skips: a wheel
without _core, without the libraries _core needs, or without the engine
library fails instead of passing through ``importorskip``.
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import math
import os

import numpy as np

import gpr_optim
import gpr_optim._core as core
from gpr_optim import engine as engine_module


def test_core_imports_and_versions_agree():
    assert gpr_optim._core_import_error is None
    assert gpr_optim.__version__ == core.__version__
    assert gpr_optim.__version__ == importlib.metadata.version("gpr_optim")


def test_engine_library_loads():
    path = engine_module._default_library_path()
    if not os.environ.get("GPR_ENGINE_LIBRARY"):
        # An installed wheel resolves the copy inside the package.
        assert os.path.dirname(path) == engine_module._PACKAGE_DIR
    ctypes.CDLL(path)


def test_engine_answers_a_cold_query_from_the_oracle():
    def morse(positions, atomic_numbers, box):
        d = positions[1] - positions[0]
        r = float(np.linalg.norm(d))
        ex = math.exp(-1.7 * (r - 0.74))
        dedr = 2.0 * 0.1 * 1.7 * ex * (1.0 - ex)
        forces = np.zeros((2, 3))
        forces[0] = dedr * d / r
        forces[1] = -forces[0]
        return 0.1 * (1.0 - ex) ** 2, forces

    engine = engine_module.ActiveGPEngine(morse)
    try:
        positions = np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]])
        energy, forces, _ = engine.force(positions, [1, 1], np.eye(3) * 25.0)
        expected_energy, expected_forces = morse(positions, None, None)
        assert energy == expected_energy
        np.testing.assert_allclose(forces, expected_forces)
        assert engine.acquisitions == 1
    finally:
        engine.close()


def _cu2(bond):
    from ase import Atoms

    return Atoms(
        "Cu2", positions=[[0.0, 0.0, 0.0], [bond, 0.0, 0.0]], cell=[12.0] * 3
    )


def test_dimer_runs_from_the_installed_package():
    from ase.calculators.emt import EMT

    gp = gpr_optim.GaussianProcess(uncertainty="map")
    dimer = gpr_optim.GPDimer(_cu2(2.4), oracle=EMT(), gp=gp, verbose=False)
    dimer.run(fmax=0.05, steps=5)
    assert dimer.oracle_calls > 0
    assert dimer.nsteps == gp.n_observations > 0
    assert np.isfinite(dimer.energy_eV)


def test_neb_runs_from_the_installed_package():
    from ase.calculators.emt import EMT

    gp = gpr_optim.GaussianProcess(uncertainty="map")
    neb = gpr_optim.GPNEB.from_endpoints(
        _cu2(2.4),
        _cu2(2.8),
        3,
        oracle=EMT(),
        gp=gp,
        path_method="linear",
        verbose=False,
    )
    neb.run(fmax=0.5, steps=3)
    assert neb.oracle_calls > 0
    assert neb.nsteps == gp.n_observations > 0
    assert np.isfinite(neb.barrier_eV)
