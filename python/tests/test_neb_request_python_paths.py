# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The per-thread SIDPP request must not outlive the Python NEB searches.

``neb_request_sidpp`` sets a request that the next C API NEB search on the
thread consumes. ``gp_neb`` and ``run_ocineb`` take their settings from
``GPNEBConfig`` and never read it, so they clear it: a request set before them
must not reach the search that follows.
"""

from __future__ import annotations

import numpy as np
import pytest

import gpr_optim
import gpr_optim._core as core
from gpr_optim.errors import InvalidArgumentError

N_ATOMS = 3
N_INTERIOR = 5

REACTANT = np.array(
    [-0.5612310241546865, 0.0, 0.0, 0.5612310241546865, 0.0, 0.0, -0.75, 0.95, 0.15]
)
PRODUCT = np.array(
    [-0.5612310241546865, 0.0, 0.0, 0.5612310241546865, 0.0, 0.0, 0.75, -0.95, 0.35]
)
Z = np.full(N_ATOMS, 18, dtype=np.int32)
BOX = np.eye(3) * 20.0

MB_REACTANT = np.array([-0.558224, 1.441726])
MB_PRODUCT = np.array([0.623499, 0.028038])


def _lj_force(positions, atomic_numbers, cell):
    pos = np.asarray(positions, dtype=np.float64).reshape(-1)
    energy, gradient = core.potential_lj(pos, len(atomic_numbers))
    return float(energy), (-gradient).reshape(-1, 3), 1e-4, 2e-4


def muller_brown(x):
    a = np.array([-200.0, -100.0, -170.0, 15.0])
    b = np.array([-1.0, -1.0, -6.5, 0.7])
    c = np.array([0.0, 0.0, 11.0, 0.6])
    d = np.array([-10.0, -10.0, -6.5, 0.7])
    x0 = np.array([1.0, 0.0, -0.5, -1.0])
    y0 = np.array([0.0, 0.5, 1.5, 1.0])
    dx, dy = x[0] - x0, x[1] - y0
    terms = a * np.exp(b * dx**2 + c * dx * dy + d * dy**2)
    gx = np.sum(terms * (2 * b * dx + c * dy))
    gy = np.sum(terms * (c * dx + 2 * d * dy))
    return float(np.sum(terms)), np.array([gx, gy])


def _standard_config(**fields):
    config = core.GPNEBConfig()
    config.mode = core.NEBMode.Standard
    config.verbose = False
    config.max_outer_iter = 400
    config.conv_tol = 0.5
    for name, value in fields.items():
        setattr(config, name, value)
    return config


def _initial_band():
    """Initial path of a C API search; its initializer reads the request."""
    pot = gpr_optim.from_rgpot(_lj_force)
    config = _standard_config(max_outer_iter=0, use_idpp=True, n_atoms=N_ATOMS)
    result = core.neb_search_potential(
        pot, Z, BOX, REACTANT, PRODUCT, N_INTERIOR, config
    )
    return np.array(result.image_energies())


def _failing_oracle(x):
    raise RuntimeError("the oracle always fails")


@pytest.fixture(autouse=True)
def no_pending_request():
    # A search that finishes consumes whatever request is pending.
    _initial_band()
    yield
    _initial_band()


def test_the_references_are_distinguishable():
    sidpp = _initial_band()
    core.neb_request_sidpp(False)
    idpp = _initial_band()
    assert not np.array_equal(sidpp, idpp)
    assert np.array_equal(_initial_band(), sidpp)


def _gp_neb_search():
    result = core.gp_neb(muller_brown, MB_REACTANT, MB_PRODUCT, 7, _standard_config())
    assert result.converged
    return result


def _gp_neb_failing_search():
    with pytest.raises(Exception):
        core.gp_neb(_failing_oracle, MB_REACTANT, MB_PRODUCT, 7, _standard_config())


def _run_ocineb_search():
    result = core.run_ocineb(
        muller_brown,
        MB_REACTANT,
        MB_PRODUCT,
        7,
        _standard_config(),
        core.OCINEBConfig(),
    )
    assert result is not None


PYTHON_SEARCHES = [
    pytest.param(_gp_neb_search, id="gp_neb"),
    pytest.param(_gp_neb_failing_search, id="gp_neb-rejected"),
    pytest.param(_run_ocineb_search, id="run_ocineb"),
]


@pytest.mark.parametrize("python_search", PYTHON_SEARCHES)
def test_python_neb_clears_the_sidpp_request(python_search):
    sidpp = _initial_band()
    core.neb_request_sidpp(False)
    python_search()
    assert np.array_equal(_initial_band(), sidpp)


def _invalid_neb_search_potential():
    core.neb_search_potential(
        gpr_optim.from_rgpot(_lj_force),
        Z,
        BOX,
        REACTANT,
        PRODUCT[:-1],
        N_INTERIOR,
        _standard_config(),
    )


def _invalid_neb_search_gp_potential():
    core.neb_search_gp_potential(
        gpr_optim.from_rgpot(_lj_force),
        gpr_optim.AtomsConfiguration(),
        REACTANT,
        PRODUCT[:-1],
        N_INTERIOR,
        _standard_config(),
    )


def _invalid_neb_search_local():
    core.neb_search_local(muller_brown, REACTANT, PRODUCT[:-1], N_INTERIOR)


def _invalid_neb_search_local_potential():
    core.neb_search_local_potential(
        gpr_optim.from_rgpot(_lj_force),
        REACTANT,
        PRODUCT[:-1],
        N_INTERIOR,
    )


def _invalid_neb_search_periodic():
    core.neb_search_periodic(muller_brown, REACTANT, PRODUCT[:-1], N_INTERIOR)


def _invalid_neb_search_periodic_potential():
    core.neb_search_periodic_potential(
        gpr_optim.from_rgpot(_lj_force),
        REACTANT,
        PRODUCT[:-1],
        N_INTERIOR,
    )


PYTHON_C_API_SEARCHES = [
    pytest.param(_invalid_neb_search_potential, id="potential"),
    pytest.param(_invalid_neb_search_gp_potential, id="gp-potential"),
    pytest.param(_invalid_neb_search_local, id="local"),
    pytest.param(_invalid_neb_search_local_potential, id="local-potential"),
    pytest.param(_invalid_neb_search_periodic, id="periodic"),
    pytest.param(_invalid_neb_search_periodic_potential, id="periodic-potential"),
]


@pytest.mark.parametrize("python_search", PYTHON_C_API_SEARCHES)
def test_python_c_api_shape_error_clears_the_sidpp_request(python_search):
    sidpp = _initial_band()
    core.neb_request_sidpp(False)
    with pytest.raises(InvalidArgumentError, match="initial and final_state"):
        python_search()
    assert np.array_equal(_initial_band(), sidpp)
