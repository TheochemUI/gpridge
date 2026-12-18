# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Tests for StudentTProcessRegression Python bindings."""

import gpridge
import numpy as np
import pytest


def _make_lj_problem():
    n_obs = 5
    R = np.zeros((n_obs, 6), dtype=np.float64)
    E = np.zeros((n_obs, 1), dtype=np.float64)
    G = np.zeros((n_obs, 6), dtype=np.float64)
    for i in range(n_obs):
        dx = 1.0 + 0.12 * i
        dy = 0.04 * i
        R[i, 3] = dx
        R[i, 4] = dy
        r2 = dx * dx + dy * dy
        inv6 = r2**-3
        inv12 = inv6 * inv6
        E[i, 0] = 4.0 * (inv12 - inv6)
        dE_dr_over_r = 4.0 * (-12.0 * inv12 + 6.0 * inv6) / r2
        G[i, 0] = -dE_dr_over_r * dx
        G[i, 1] = -dE_dr_over_r * dy
        G[i, 3] = dE_dr_over_r * dx
        G[i, 4] = dE_dr_over_r * dy

    obs = gpridge.Observation()
    obs.R = R
    obs.E = E
    obs.G = G

    cfg = gpridge.AtomsConfiguration()
    cfg.positions = R[:1].copy()
    cfg.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    cfg.id = np.arange(2, dtype=np.uint32).reshape(1, 2)
    cfg.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
    cfg.atomic_masses = np.array([39.948, 39.948])
    gpridge.initialize_atoms_config(
        cfg, np.zeros(2, dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )

    params = gpridge.default_gpr_parameters()
    params["report_level"] = 0

    return cfg, obs, params


def _predict(model):
    q = np.array([[0.0, 0.0, 0.0, 1.07, 0.03, 0.0]], dtype=np.float64)
    mean_obs = gpridge.Observation()
    var_obs = gpridge.Observation()
    for target in (mean_obs, var_obs):
        target.R = q.copy()
        target.E = np.zeros((1, 1), dtype=np.float64)
        target.G = np.zeros((1, 6), dtype=np.float64)
    model.calculate_potential(mean_obs)
    model.calculate_variance(var_obs)
    return (
        np.asarray(mean_obs.E).copy(),
        np.asarray(mean_obs.G).copy(),
        np.asarray(var_obs.E).copy(),
        np.asarray(var_obs.G).copy(),
    )


class TestStudentTProcess:
    def test_construction(self):
        tp = gpridge.StudentTProcessRegression()
        assert tp.get_hyperprior_a() == pytest.approx(1e-20)
        assert tp.get_hyperprior_b() == pytest.approx(1e-20)

    def test_hyperprior_params(self):
        tp = gpridge.StudentTProcessRegression()
        tp.set_hyperprior_parameters(1.5, 2.5)
        assert tp.get_hyperprior_a() == pytest.approx(1.5)
        assert tp.get_hyperprior_b() == pytest.approx(2.5)

    def test_inherits_gp_methods(self):
        """TP should have all GP methods via inheritance."""
        tp = gpridge.StudentTProcessRegression()
        assert hasattr(tp, "initialize")
        assert hasattr(tp, "optimize")
        assert hasattr(tp, "calculate_potential")
        assert hasattr(tp, "calculate_variance")
        assert hasattr(tp, "get_num_potential_calls")

    def test_prefactor_default(self):
        tp = gpridge.StudentTProcessRegression()
        assert tp.get_tp_prefactor() == pytest.approx(1.0)

    def test_reinit_preserves_subtype_hyperpriors_state_and_predictions(self):
        cfg, obs, params = _make_lj_problem()

        tp = gpridge.StudentTProcessRegression()
        tp.set_hyperprior_parameters(3.5, 2.5)
        tp.initialize(params, cfg)
        tp.set_hyperparameters(obs, cfg)
        tp.optimize(obs)

        alpha_before = np.asarray(tp.get_alpha()).copy()
        prefactor_before = tp.get_tp_prefactor()
        mean_e_before, mean_g_before, var_e_before, var_g_before = _predict(tp)

        params_reinit = dict(params)
        params_reinit["magnSigma2"] = tp.get_magn_sigma2()
        params_reinit["sigma2"] = tp.get_noise_sigma2()
        params_reinit["gp_sigma2"] = tp.get_sigma2()
        params_reinit["jitter_sigma2"] = tp.get_jitter()
        params_reinit["max_iter"] = 25
        tp.initialize(params_reinit, cfg)

        assert type(tp) is gpridge.StudentTProcessRegression
        assert tp.get_hyperprior_a() == pytest.approx(3.5)
        assert tp.get_hyperprior_b() == pytest.approx(2.5)
        assert tp.get_tp_prefactor() == prefactor_before
        np.testing.assert_array_equal(np.asarray(tp.get_alpha()), alpha_before)

        mean_e_after, mean_g_after, var_e_after, var_g_after = _predict(tp)
        np.testing.assert_array_equal(mean_e_after, mean_e_before)
        np.testing.assert_array_equal(mean_g_after, mean_g_before)
        np.testing.assert_array_equal(var_e_after, var_e_before)
        np.testing.assert_array_equal(var_g_after, var_g_before)

        # Changing the diagonal jitter updates the live predictive operator,
        # so the next prediction reconciles the factor rather than serving stale weights.
        params_reinit["jitter_sigma2"] = 8.0e-4
        tp.initialize(params_reinit, cfg)
        assert type(tp) is gpridge.StudentTProcessRegression
        assert tp.get_hyperprior_a() == pytest.approx(3.5)
        assert tp.get_hyperprior_b() == pytest.approx(2.5)
        assert tp.get_jitter() == pytest.approx(8.0e-4)
        mean_e_jitter, mean_g_jitter, var_e_jitter, var_g_jitter = _predict(tp)
        assert np.all(np.isfinite(mean_e_jitter))
        assert np.all(np.isfinite(mean_g_jitter))
        assert np.all(np.isfinite(var_e_jitter)) and np.all(var_e_jitter > 0.0)
        assert np.all(np.isfinite(var_g_jitter)) and np.all(var_g_jitter > 0.0)
        assert not np.array_equal(mean_e_jitter, mean_e_before)

    def test_reinit_restores_hyperpriors_and_marginal_likelihood_effect(self):
        cfg, obs, params = _make_lj_problem()

        flat = gpridge.StudentTProcessRegression()
        flat.set_hyperprior_parameters(1e-20, 1e-20)
        flat.initialize(params, cfg)
        flat.set_hyperparameters(obs, cfg)
        flat.optimize(obs)
        flat_preds = _predict(flat)

        fresh = gpridge.StudentTProcessRegression()
        fresh.set_hyperprior_parameters(1e-20, 1e-20)
        fresh.initialize(params, cfg)
        fresh.set_hyperparameters(obs, cfg)
        fresh.optimize(obs)
        fresh.set_hyperprior_parameters(3.5, 2.5)
        fresh.initialize(params, cfg)
        fresh.set_hyperparameters(obs, cfg)
        fresh.optimize(obs)
        fresh_preds = _predict(fresh)

        assert fresh.get_tp_prefactor() != flat.get_tp_prefactor()
        assert fresh_preds[2][0, 0] != flat_preds[2][0, 0]

        reused = gpridge.StudentTProcessRegression()
        reused.set_hyperprior_parameters(3.5, 2.5)
        reused.initialize(params, cfg)
        reused.set_hyperparameters(obs, cfg)
        reused.optimize(obs)
        reused.set_hyperprior_parameters(1e-20, 1e-20)
        reused.initialize(params, cfg)
        reused.set_hyperparameters(obs, cfg)
        reused.optimize(obs)
        assert reused.get_tp_prefactor() != fresh.get_tp_prefactor()

        reused.set_hyperprior_parameters(3.5, 2.5)
        reused.initialize(params, cfg)
        reused.set_hyperparameters(obs, cfg)
        reused.optimize(obs)

        assert type(reused) is gpridge.StudentTProcessRegression
        assert reused.get_hyperprior_a() == pytest.approx(3.5)
        assert reused.get_hyperprior_b() == pytest.approx(2.5)
        assert reused.get_tp_prefactor() == fresh.get_tp_prefactor()
        np.testing.assert_array_equal(
            np.asarray(reused.get_alpha()), np.asarray(fresh.get_alpha())
        )
        assert reused.get_length_scales() == fresh.get_length_scales()
        assert reused.get_magn_sigma2() == fresh.get_magn_sigma2()
        assert reused.fit_iterations() == fresh.fit_iterations()
        reused_preds = _predict(reused)
        for actual, expected in zip(reused_preds, fresh_preds):
            np.testing.assert_array_equal(actual, expected)
        assert reused_preds[2][0, 0] != flat_preds[2][0, 0]
