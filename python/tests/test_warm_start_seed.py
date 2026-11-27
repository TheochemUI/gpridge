# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""gp= on run_dimer and GPDimer loads rows and the fitted kernel."""

import numpy as np
import pytest

from gpr_optim import _api


class _Rows:
    def __init__(self, count=1, cols=3):
        self.R = np.ones((count, cols))
        self.E = np.full((count, 1), -1.5)
        self.G = np.zeros((count, cols))


def test_gp_path_is_not_dropped(monkeypatch):
    loaded = {}

    def fake_load(path):
        loaded["path"] = path
        return _Rows()

    monkeypatch.setattr("gpr_optim._core.load_gp_observations", fake_load)
    rows = _api._seed_observations(None, "saved/gp-state.npz", None)
    assert loaded["path"] == "saved/gp-state.npz"
    assert np.asarray(rows.R).shape == (1, 3)
    assert np.asarray(rows.E)[0, 0] == pytest.approx(-1.5)


def test_unknown_gp_is_an_error():
    with pytest.raises(TypeError, match="gp"):
        _api._seed_observations(None, object(), None)


def test_run_dimer_path_loads_rows_and_kernel(monkeypatch):
    applied = {}

    class FakeDimer:
        def initialize(self, params, initial_obs, mid, orient, atoms):
            applied["rows"] = initial_obs

        def get_gpr_model(self):
            return object()

        def execute(self, potential):
            applied["executed"] = True

        def preserve_seed_kernel(self):
            applied["preserved"] = True

    def fake_load(path):
        applied["loaded"] = path
        return _Rows()

    def fake_apply(model, path):
        applied["kernel"] = path

    monkeypatch.setattr(_api, "AtomicDimer", FakeDimer)
    monkeypatch.setattr("gpr_optim._core.load_gp_observations", fake_load)
    monkeypatch.setattr(
        "gpr_optim._core.apply_saved_gp_state", fake_apply, raising=False
    )
    dimer = _api.run_dimer(
        {},
        _Rows(count=0),
        _Rows(count=0),
        np.zeros((1, 3)),
        object(),
        lambda *args: 0.0,
        gp="warm/gp-state.npz",
    )
    assert isinstance(dimer, FakeDimer)
    assert applied["loaded"] == "warm/gp-state.npz"
    assert applied["kernel"] == "warm/gp-state.npz"
    assert np.asarray(applied["rows"].E)[0, 0] == pytest.approx(-1.5)
    assert applied.get("executed") is True


def test_run_dimer_fitted_gp_contributes_kernel(monkeypatch):
    applied = {}

    class FakeDimer:
        def initialize(self, *args):
            applied["rows"] = args[1]

        def get_gpr_model(self):
            return object()

        def execute(self, potential):
            pass

        def preserve_seed_kernel(self):
            pass

    class Fitted:
        n_observations = 1
        _is_fit = True

        def to_observation(self):
            return _Rows()

        def save(self, path):
            applied["saved"] = path

    def fake_apply(model, path):
        applied["kernel"] = path

    monkeypatch.setattr(_api, "AtomicDimer", FakeDimer)
    monkeypatch.setattr(
        "gpr_optim._core.apply_saved_gp_state", fake_apply, raising=False
    )
    _api.run_dimer(
        {},
        _Rows(count=0),
        _Rows(count=0),
        np.zeros((1, 3)),
        object(),
        lambda *args: 0.0,
        gp=Fitted(),
    )
    assert applied["saved"]
    assert applied["kernel"] == applied["saved"]
    assert np.asarray(applied["rows"].R).shape[0] == 1


def test_gpdimer_run_applies_saved_kernel(monkeypatch):
    applied = {}

    class FakeDimer:
        def initialize(self, *args):
            pass

        def get_gpr_model(self):
            return object()

        def set_vibrational_stencil(self, mode):
            pass

        def execute(self, potential):
            pass

        def preserve_seed_kernel(self):
            pass

        def get_final_coord_of_mid_point(self):
            return np.zeros(3)

        def get_total_force_calls(self):
            return 0

        def get_iterations(self):
            return 0

        def get_final_energy(self):
            return 0.0

        def get_converged(self):
            return False

        def get_force_stop_certified(self):
            return False

        def get_force_stop_certificate_calls(self):
            return 0

        def get_termination_reason(self):
            return "limit"

    class Chain:
        label = "test"

        def _apply_to_gpr_model(self, model):
            pass

    class Fitted:
        n_observations = 0
        _is_fit = False
        chain = Chain()

        def to_observation(self):
            return _Rows(count=0)

        def fit(self):
            pass

    class Atoms:
        constraints = []

        def __len__(self):
            return 1

        def copy(self):
            return self

        def get_positions(self):
            return np.zeros((1, 3))

        def set_positions(self, positions):
            pass

    def fake_apply(model, path):
        applied["kernel"] = path

    def fake_load(path):
        applied["loaded"] = path
        return _Rows()

    monkeypatch.setattr(
        "gpr_optim.dimer._driver._frozen_indices", lambda atoms: []
    )
    monkeypatch.setattr("gpr_optim._core.AtomicDimer", FakeDimer)
    monkeypatch.setattr("gpr_optim._core.PotentialWrapper", lambda fn: fn)
    monkeypatch.setattr("gpr_optim._core.load_gp_observations", fake_load)
    monkeypatch.setattr(
        "gpr_optim._core.apply_saved_gp_state", fake_apply, raising=False
    )
    monkeypatch.setattr(
        "gpr_optim.ase_bridge.make_atoms_configuration",
        lambda *args, **kwargs: object(),
    )

    from gpr_optim.dimer import GPDimer

    dimer = GPDimer(Atoms(), oracle=object(), gp=Fitted(), init_data="band/gp-state.npz")
    dimer.run(fmax=0.05, steps=1)
    assert applied["loaded"] == "band/gp-state.npz"
    assert applied["kernel"] == "band/gp-state.npz"
