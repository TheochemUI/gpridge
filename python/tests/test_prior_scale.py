# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The published dimer prior is explicit, and a bad scale fails loudly."""

import numpy as np
import pytest

import gpr_optim
from gpr_optim import GaussianProcessRegression, InvalidArgumentError
from gpr_optim._api import default_parameters
from gpr_optim._core import canonical_dimer_parameters


def test_default_parameters_store_the_published_prior():
    # Zero is not a sentinel. The densities divide by nu and s2, so the
    # literal matches default_gpr_parameters and gpr_model_config_defaults.
    # canonical_dimer_parameters restates the same values; a dimer dict
    # that omitted them would leave a caller who skips the update at 0.
    params = default_parameters()
    assert params["prior_mu"] == 0.0
    assert params["prior_nu"] == 20.0
    assert params["prior_s2"] == 1.0
    canon = canonical_dimer_parameters(0)
    assert canon["prior_mu"] == 0.0
    assert canon["prior_nu"] == 20.0
    assert canon["prior_s2"] == 1.0


def test_sqrtt_rejects_nonpositive_nu():
    prior = gpr_optim.PriorSqrtt()
    prior.mu = 0.0
    prior.s2 = 1.0
    prior.nu = 0.0
    with pytest.raises(InvalidArgumentError, match="nu"):
        prior.calculate_log_prior(np.array([[1.0]]))


def test_gaussian_rejects_nonpositive_s2():
    prior = gpr_optim.PriorGaussian()
    prior.mu = 0.0
    prior.s2 = 0.0
    with pytest.raises(InvalidArgumentError, match="s2"):
        prior.calculate_log_prior(np.array([[1.0]]))


def _two_atoms():
    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = np.zeros((1, 6))
    cfg.positions[0, 3] = 1.2
    cfg.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    cfg.id = np.array([[0, 1]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
    gpr_optim.initialize_atoms_config(
        cfg, np.array([0, 0], dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )
    return cfg


def test_initialize_rejects_nonpositive_prior():
    params = gpr_optim.default_gpr_parameters()
    params["prior_nu"] = 0.0
    extended_model = GaussianProcessRegression()
    extended_model.initialize(params, _two_atoms())
    with pytest.raises(InvalidArgumentError, match="nu"):
        extended_model.set_model_profile(gpr_optim.GPModelProfile.GPRD_ZBL)

    classic_model = GaussianProcessRegression()
    classic_model.set_model_profile(gpr_optim.GPModelProfile.GPRD_ZBL)
    with pytest.raises(InvalidArgumentError, match="nu"):
        classic_model.initialize(params, _two_atoms())

    params = gpr_optim.default_gpr_parameters()
    params["prior_s2"] = float("nan")
    model = GaussianProcessRegression()
    with pytest.raises(InvalidArgumentError, match="s2"):
        model.initialize(params, _two_atoms())
