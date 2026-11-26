# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Minimizer secant configuration and result fields on the Python binding."""

import math

import numpy as np
import pytest

import gpr_optim
from gpr_optim import (
    InternalError,
    InvalidArgumentError,
    MinimizationConfig,
    SecantHessianConfig,
    SecantHessianMethod,
    SecantSeedStatus,
    gp_minimize,
    initialize_atoms_config,
)


def _atoms():
    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = np.zeros((1, 6))
    cfg.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    cfg.id = np.array([[0, 1]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
    initialize_atoms_config(
        cfg, np.array([0, 0], dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )
    return cfg


def _start():
    return np.array([0.0, 0.0, 0.0, 3.0, 0.0, 0.0])


def _harmonic(positions):
    x = np.asarray(positions, dtype=np.float64)
    return float(0.5 * np.dot(x - 2.0, x - 2.0)), x - 2.0


def test_secant_config_defaults_and_docstrings():
    config = MinimizationConfig()
    secant = config.secant
    assert isinstance(secant, SecantHessianConfig)
    assert secant.method == SecantHessianMethod.Bofill
    assert secant.consistency_check is False
    assert secant.quadratic_prior_mean is False
    assert secant.seed_curvature is False
    assert secant.consistency_relative_tolerance == pytest.approx(0.25)
    assert secant.finite_difference_step == pytest.approx(1.0e-3)
    assert "finite oracle energy" in SecantHessianConfig.__doc__
    assert "off by default" in MinimizationConfig.secant.__doc__
    assert "Accepted true-force secant pairs." in (
        gpr_optim.MinimizationResult.secant_pairs.__doc__
    )
    assert "NoAcceptedPair" in SecantSeedStatus.__doc__ or hasattr(
        SecantSeedStatus, "NoAcceptedPair"
    )


def test_secant_config_assignment_round_trip():
    config = MinimizationConfig()
    config.secant.method = SecantHessianMethod.BFGS
    config.secant.consistency_check = True
    config.secant.quadratic_prior_mean = True
    config.secant.seed_curvature = True
    config.secant.consistency_relative_tolerance = 1.0e-6
    config.secant.finite_difference_step = 2.0e-3
    assert config.secant.method == SecantHessianMethod.BFGS
    assert config.secant.consistency_check is True
    assert config.secant.quadratic_prior_mean is True
    assert config.secant.seed_curvature is True
    assert config.secant.consistency_relative_tolerance == pytest.approx(1.0e-6)
    assert config.secant.finite_difference_step == pytest.approx(2.0e-3)

    replacement = SecantHessianConfig()
    replacement.method = SecantHessianMethod.SR1
    replacement.consistency_check = True
    config.secant = replacement
    assert config.secant.method == SecantHessianMethod.SR1
    assert config.secant.consistency_check is True
    assert config.secant.quadratic_prior_mean is False


def test_minimizer_result_exposes_secant_fields():
    config = MinimizationConfig()
    config.verbose = False
    config.max_iter = 1
    config.max_oracle_calls = 6
    config.gp_train_iter = 4
    config.n_initial_perturb = 1
    config.secant.method = SecantHessianMethod.BFGS
    config.secant.seed_curvature = True
    config.secant.quadratic_prior_mean = True
    config.secant.consistency_check = True
    config.secant.consistency_relative_tolerance = 1.0

    result = gp_minimize(_harmonic, _start(), _atoms(), config)

    assert result.secant_pairs >= 1
    assert result.secant_update_failures == 0
    assert result.secant_curvature_seed_steps >= 1
    assert result.secant_curvature_seed_refusals == 0
    assert result.last_secant_seed_status == SecantSeedStatus.Seeded
    assert result.finite_difference_hvp_calls == 0
    assert math.isfinite(result.last_secant_relative_error)
    assert isinstance(result.energy_trajectory, list)


def test_minimization_seed_rejects_sr1_before_the_oracle():
    config = MinimizationConfig()
    config.verbose = False
    config.max_oracle_calls = 4
    config.secant.method = SecantHessianMethod.SR1
    config.secant.seed_curvature = True
    calls = {"n": 0}

    def oracle(positions):
        calls["n"] += 1
        return _harmonic(positions)

    with pytest.raises(InvalidArgumentError, match="BFGS"):
        gp_minimize(oracle, _start(), _atoms(), config)
    assert calls["n"] == 0


def test_nonfinite_reference_energy_is_a_reported_error():
    config = MinimizationConfig()
    config.verbose = False
    config.max_iter = 1
    config.max_oracle_calls = 6
    config.gp_train_iter = 1
    config.n_initial_perturb = 1
    config.perturb_scale = 0.2
    config.seed = 42
    config.secant.method = SecantHessianMethod.BFGS
    config.secant.quadratic_prior_mean = True
    calls = {"n": 0}

    def oracle(positions):
        calls["n"] += 1
        energy, gradient = _harmonic(positions)
        if calls["n"] >= 2:
            energy = float("nan")
        return energy, gradient

    with pytest.raises(InternalError, match="finite oracle energy"):
        gp_minimize(oracle, _start(), _atoms(), config)
    assert calls["n"] >= 2
