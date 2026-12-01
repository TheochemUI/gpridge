# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""gp= on run_dimer and GPDimer loads rows and the fitted kernel."""

from pathlib import Path

import numpy as np
import pytest

from gpridge import _api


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

    monkeypatch.setattr("gpridge._core.load_gp_observations", fake_load)
    rows = _api._seed_observations(None, "saved/gp-state.npz", None)
    assert loaded["path"] == "saved/gp-state.npz"
    assert np.asarray(rows.R).shape == (1, 3)
    assert np.asarray(rows.E)[0, 0] == pytest.approx(-1.5)


def test_explicit_and_fitted_seed_rows_are_combined():
    explicit = _Rows()
    explicit.R[0] = 0
    empty = _Rows(count=0)

    class Fitted:
        n_observations = 1

        def to_observation(self):
            return _Rows()

    rows = _api._seed_observations(explicit, Fitted(), empty)
    np.testing.assert_array_equal(rows.R, [[0, 0, 0], [1, 1, 1]])
    np.testing.assert_array_equal(rows.E, [[-1.5], [-1.5]])
    np.testing.assert_array_equal(rows.G, np.zeros((2, 3)))


def test_dimer_kernel_save_failure_removes_partial_state():
    class Fitted:
        _is_fit = True

        def save(self, path):
            self.path = Path(path)
            self.path.write_bytes(b"partial state")
            raise OSError("could not write the saved GP seed")

    gp = Fitted()
    with pytest.raises(OSError, match="could not write the saved GP seed"):
        _api.install_dimer_kernel(object(), gp)
    assert not gp.path.exists()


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
    monkeypatch.setattr("gpridge._core.load_gp_observations", fake_load)
    monkeypatch.setattr("gpridge._core.apply_saved_gp_state", fake_apply, raising=False)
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
    assert applied.get("preserved") is True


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
    monkeypatch.setattr("gpridge._core.apply_saved_gp_state", fake_apply, raising=False)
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
            applied["preserved"] = True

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

    monkeypatch.setattr("gpridge.dimer._driver._frozen_indices", lambda atoms: [])
    monkeypatch.setattr("gpridge._core.AtomicDimer", FakeDimer)
    monkeypatch.setattr("gpridge._core.PotentialWrapper", lambda fn: fn)
    monkeypatch.setattr("gpridge._core.load_gp_observations", fake_load)
    monkeypatch.setattr("gpridge._core.apply_saved_gp_state", fake_apply, raising=False)
    monkeypatch.setattr(
        "gpridge.ase_bridge.make_atoms_configuration",
        lambda *args, **kwargs: object(),
    )

    from gpridge.dimer import GPDimer

    dimer = GPDimer(
        Atoms(), oracle=object(), gp=Fitted(), init_data="band/gp-state.npz"
    )
    dimer.run(fmax=0.05, steps=1)
    assert applied["loaded"] == "band/gp-state.npz"
    assert applied["kernel"] == "band/gp-state.npz"
    assert applied.get("preserved") is True


def _bowl(positions):
    x = np.asarray(positions, dtype=np.float64)
    return float(np.dot(x, x)), 2.0 * x


def test_unsupported_gp_is_a_type_error_on_every_search():
    import gpridge
    from gpridge import GPNEBConfig, MinimizationConfig, NEBMode, gp_minimize
    from gpridge._core import gp_neb

    neb = GPNEBConfig()
    neb.mode = NEBMode.GP_LOCAL
    neb.max_outer_iter = 0
    neb.gp_local_pair_cutoff = 0.0
    neb.gp_local_inner_max = 1
    neb.verbose = False
    neb.n_atoms = 1
    with pytest.raises(TypeError, match="not object"):
        gp_neb(
            _bowl,
            np.zeros(3),
            np.array([0.2, 0.0, 0.0]),
            1,
            neb,
            gp=object(),
        )

    cfg = gpridge.AtomsConfiguration()
    cfg.positions = np.zeros((1, 3))
    cfg.is_frozen = np.zeros((1, 1), dtype=np.uint8)
    cfg.id = np.array([[0]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[1]], dtype=np.int32)
    gpridge.initialize_atoms_config(
        cfg, np.array([0], dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )
    mini = MinimizationConfig()
    mini.max_iter = 0
    mini.n_initial_perturb = 0
    mini.max_oracle_calls = 1
    mini.verbose = False
    with pytest.raises(TypeError, match="not object"):
        gp_minimize(_bowl, np.zeros(3), cfg, mini, gp=object())


def test_search_local_reports_seeded_rows_and_refuses_a_bad_width():
    from gpridge import InternalError, Observation
    from gpridge.neb import search_local

    obs = Observation()
    obs.R = np.array([[0.05, 0.0, 0.0]])
    obs.E = np.array([[0.01]])
    obs.G = np.array([[0.05, 0.0, 0.0]])
    result = search_local(
        _bowl,
        np.array([0.3, 0.0, 0.0]),
        np.array([-0.2, 0.0, 0.0]),
        n_images=1,
        fmax=1.0,
        steps=1,
        init_data=obs,
    )
    assert result.prior_observations == 1

    wide = Observation()
    wide.R = np.zeros((1, 6))
    wide.E = np.zeros((1, 1))
    wide.G = np.zeros((1, 6))
    with pytest.raises(InternalError, match="coordinates do not match"):
        search_local(
            _bowl,
            np.zeros(3),
            np.array([0.2, 0.0, 0.0]),
            n_images=1,
            fmax=1.0,
            steps=1,
            init_data=wide,
        )


def test_gpdimer_packed_seed_accepts_a_frozen_atom_that_is_not_a_suffix(
    monkeypatch,
):
    captured = {}

    class FakeDimer:
        def initialize(self, params, init_obs, middle, orient, cfg):
            captured["R"] = np.array(init_obs.R, copy=True)
            captured["G"] = np.array(init_obs.G, copy=True)

        def get_gpr_model(self):
            return None

        def set_vibrational_stencil(self, mode):
            pass

        def execute(self, potential):
            pass

        def get_final_coord_of_mid_point(self):
            return np.zeros(6)

        def get_total_force_calls(self):
            return 0

        def get_iterations(self):
            return 0

        def get_final_energy(self):
            return 0.0

        def get_converged(self):
            return False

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
            return 3

        def copy(self):
            return self

        def get_positions(self):
            return np.zeros((3, 3))

        def set_positions(self, positions):
            pass

    packed = np.arange(6, dtype=np.float64).reshape(1, 6)

    def fake_load(path):
        rows = _Rows(count=1, cols=6)
        rows.R = packed.copy()
        rows.G = packed.copy() + 10.0
        return rows

    monkeypatch.setattr(
        "gpridge.dimer._driver._frozen_indices", lambda atoms: np.array([0])
    )
    monkeypatch.setattr("gpridge._core.AtomicDimer", FakeDimer)
    monkeypatch.setattr("gpridge._core.PotentialWrapper", lambda fn: fn)
    monkeypatch.setattr("gpridge._core.load_gp_observations", fake_load)
    monkeypatch.setattr(
        "gpridge.ase_bridge.make_atoms_configuration",
        lambda *args, **kwargs: object(),
    )

    from gpridge.dimer import GPDimer

    dimer = GPDimer(
        Atoms(), oracle=object(), gp=Fitted(), init_data="packed/gp-state.npz"
    )
    dimer.run(fmax=0.05, steps=1)
    np.testing.assert_allclose(captured["R"], packed)
    np.testing.assert_allclose(captured["G"], packed + 10.0)
