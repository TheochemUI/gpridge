# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The installed package carries working native code.

The wheel workflow runs this file first. Checks that need the
gpridge distribution skip when it is not installed. An installed
wheel without _core, without the libraries _core needs, or without the
engine library fails instead of passing through ``importorskip``.
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import math
import os
import subprocess
import sys

import numpy as np

import pytest

import gpridge
import gpridge._core as core
from gpridge import engine as engine_module


def _installed_gpridge():
    try:
        importlib.metadata.version("gpridge")
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _require_installed_gpridge():
    if not _installed_gpridge():
        pytest.skip("gpridge is not installed")


@pytest.mark.installed_distribution
def test_instanton_gp_helpers_in_the_installed_package(tmp_path):
    _require_installed_gpridge()
    script = """
from importlib import import_module
from importlib.util import find_spec
import warnings

helpers = (
    'gpridge.instanton.circle_hess',
    'gpridge.instanton.cokriging',
    'gpridge.instanton.gate',
    'gpridge.instanton.manifold_ef',
)
with warnings.catch_warnings(record=True) as captured:
    warnings.simplefilter("always")
    import_module("gpridge")
    assert not any("gpridge.instanton is experimental" in str(w.message) for w in captured)
    for name in helpers:
        assert import_module(name).__name__ == name
messages = [w for w in captured if "gpridge.instanton is experimental" in str(w.message)]
assert len(messages) == 1
assert issubclass(messages[0].category, UserWarning)
for module in ('action_opt', 'bead', 'cbe', 'fdstep', 'gfn2', 'outer', 'solve', 'spectral'):
    assert find_spec(f'gpridge.instanton.{module}') is None
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_core_imports_and_versions_agree():
    _require_installed_gpridge()
    assert gpridge._core_import_error is None
    assert gpridge.__version__ == core.__version__
    assert gpridge.__version__ == importlib.metadata.version("gpridge")


def test_engine_library_loads():
    path = engine_module._default_library_path()
    if not os.environ.get("GPR_ENGINE_LIBRARY") and _installed_gpridge():
        # An installed wheel resolves the copy inside the package.
        assert os.path.dirname(path) == engine_module._PACKAGE_DIR
    ctypes.CDLL(path)


def test_neighbour_libraries_load_from_the_package():
    _require_installed_gpridge()
    # rgpot is linked into _core and opens both from the directory of _core.
    package = os.path.dirname(core.__file__)
    suffix = "dylib" if sys.platform == "darwin" else "so"
    for name in ("linkcell", "minimage"):
        ctypes.CDLL(os.path.join(package, f"lib{name}.{suffix}"))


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

    return Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [bond, 0.0, 0.0]], cell=[12.0] * 3)


def test_dimer_runs_from_the_installed_package():
    from ase.calculators.emt import EMT

    gp = gpridge.GaussianProcess(uncertainty="map")
    dimer = gpridge.GPDimer(_cu2(2.4), oracle=EMT(), gp=gp, verbose=False)
    dimer.run(fmax=0.05, steps=5)
    assert dimer.oracle_calls > 0
    assert dimer.nsteps == gp.n_observations > 0
    assert np.isfinite(dimer.energy_eV)


def test_neb_runs_from_the_installed_package():
    from ase.calculators.emt import EMT

    gp = gpridge.GaussianProcess(uncertainty="map")
    neb = gpridge.GPNEB.from_endpoints(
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
