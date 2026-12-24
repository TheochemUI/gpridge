"""C ABI 1.30: a kept hyperparameter fit, a named potential, and the build report."""

import numpy as np
import pytest

import gpridge
from gpridge._core import (
    build_report,
    minimize_potential,
    neb_request_restart,
    neb_request_rgmin_method,
    potential_from_name,
    set_tile_threads,
    tile_threads,
)


def _prepared(rows, energy, gradient):
    cfg = gpridge.AtomsConfiguration()
    cfg.positions = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    cfg.is_frozen = np.array([[0, 0]], dtype=np.uint8)
    cfg.id = np.array([[0, 1]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[1, 1]], dtype=np.int32)
    gpridge.initialize_atoms_config(
        cfg, np.array([0, 0], dtype=np.uint32), cfg.positions.copy(), 5.0, 1
    )
    obs = gpridge.Observation()
    obs.R = np.asarray(rows, dtype=np.float64)
    obs.E = np.asarray(energy, dtype=np.float64).reshape(-1, 1)
    obs.G = np.asarray(gradient, dtype=np.float64)
    model = gpridge.GaussianProcessRegression()
    params = gpridge.default_gpr_parameters()
    params["max_iter"] = 1
    params["tolerance_func"] = 1.0e-18
    params["tolerance_sol"] = 1.0e-18
    params["gp_sigma2"] = 1.0e-8
    params["jitter_sigma2"] = 0.0
    model.initialize(params, cfg)
    model.set_fit_rows(0)
    model.set_sigma2(1.0e-8)
    model.set_hyperparameters(obs, cfg)
    return model, obs


def test_contradicting_geometries_keep_the_scales():
    rows = np.array(
        [[0.0, 0.0, 0.0, 0.2, 0.0, 0.0], [0.0, 0.0, 0.0, 0.2, 0.0, 0.0]]
    )
    model, obs = _prepared(rows, [0.0, 1.0], np.zeros((2, 6)))
    model.optimize(obs)
    failed, reason, _likelihood, scales = model.fit_kept()
    assert failed is True
    assert reason != "unset"
    assert len(scales) == model.n_lengthscales()


def test_constant_energy_keeps_the_scales():
    rows = np.array(
        [
            [0.0, 0.0, 0.0, 0.4, 0.1, -0.2],
            [0.1, 0.2, 0.0, 0.5, 0.0, 0.1],
            [0.2, -0.1, 0.1, 0.3, 0.2, 0.0],
        ]
    )
    model, obs = _prepared(rows, [1.0, 1.0, 1.0], np.zeros((3, 6)))
    model.optimize(obs)
    failed, reason, _likelihood, _scales = model.fit_kept()
    assert failed is True
    assert reason != "unset"


def test_nonfinite_energy_is_rejected_before_the_fit():
    rows = np.array(
        [[0.0, 0.0, 0.0, 0.2, 0.0, 0.0], [0.1, 0.0, 0.0, 0.3, 0.0, 0.0]]
    )
    energy = np.array([0.0, np.nan])
    with pytest.raises(gpridge.GPRidgeError, match="finite"):
        _prepared(rows, energy, np.zeros((2, 6)))


def test_named_lj_and_morse_differ():
    box = np.array([40.0, 0, 0, 0, 40.0, 0, 0, 0, 40.0], dtype=np.float64)
    z = np.array([1, 1], dtype=np.int32)
    positions = np.array([0.0, 0.0, 0.0, 1.2, 0.0, 0.0], dtype=np.float64)
    lj = potential_from_name("lj", "")
    morse = potential_from_name("morse", "De=1 a=1.5 re=1.0 cutoff=8")
    other = potential_from_name("morse", "De=2 a=1.5 re=1.0 cutoff=8")
    assert np.isfinite(lj.energy(positions, z, box))
    assert morse.energy(positions, z, box) != other.energy(positions, z, box)


def test_unknown_name_and_missing_engine_are_statuses():
    with pytest.raises(gpridge.GPRidgeError):
        potential_from_name("not-a-potential", "")
    with pytest.raises(gpridge.GPRidgeError) as caught:
        potential_from_name("nwchem", "library=libnwchemc.so")
    assert str(caught.value)


def test_minimize_on_a_named_potential_returns():
    box = np.eye(3, dtype=np.float64).reshape(-1) * 20.0
    z = np.array([1, 1], dtype=np.int32)
    x = np.array([0.0, 0.0, 0.0, 1.2, 0.0, 0.0], dtype=np.float64)
    atoms = gpridge.AtomsConfiguration()
    atoms.positions = x.reshape(1, -1)
    atoms.atomic_nrs = z.reshape(1, -1)
    atoms.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    pot = potential_from_name("lj", "")
    try:
        _x, energy, _g, _converged, calls = minimize_potential(
            pot, z, box, x, atoms, 1
        )
    except gpridge.NotConvergedError:
        return
    assert np.isfinite(energy)
    assert calls >= 0


def test_rgmin_method_restart_and_tile_threads():
    neb_request_rgmin_method("lbfgs")
    with pytest.raises(gpridge.GPRidgeError):
        neb_request_rgmin_method("newton")
    neb_request_restart("")
    with pytest.raises(gpridge.GPRidgeError):
        neb_request_restart("/no/such/gpridge-restart")
    previous = tile_threads()
    set_tile_threads(3)
    assert tile_threads() == 3
    with pytest.raises(gpridge.GPRidgeError):
        set_tile_threads(0)
    assert tile_threads() == 3
    set_tile_threads(previous if previous >= 1 else 1)


def test_build_report_names_the_library_and_the_linked_codes():
    text = build_report()
    assert "gpridge" in text
    assert "eigen " in text
    assert "rgmin " in text


def test_rgmin_modes_follow_the_existing_ones():
    mode = gpridge.HyperparameterOptimizationMode
    assert int(mode.SCG) == 0
    assert int(mode.INLA) == 1
    assert int(mode.MAP_LBFGS) == 2
    assert int(mode.RGMIN_SCG) == 3
    assert int(mode.RGMIN_OPT) == 4
