from __future__ import annotations

import numpy as np
import pytest

from gpr_optim import default_gpr_parameters
from gpr_optim._core import (
    AtomsConfiguration,
    ExpertMergeRule,
    GaussianProcessRegression,
    KennedyOHaganModel,
    Kernel,
    KohKernelFamily,
    Observation,
    PosteriorCommittee,
    Prior,
    apply_prior_merge,
    bayesian_committee_machine,
    generalized_product_of_experts,
    initialize_atoms_config,
    learn_expert_weights,
    product_of_experts,
    robust_bayesian_committee_machine,
)


def test_kernel_algebra_sympy_and_composition() -> None:
    lengths = [0.8, 1.1]
    se = Kernel.squared_exponential(lengths, 1.3)
    matern = Kernel.matern52(lengths, 0.7)
    left = np.array([[0.3, -0.2]], dtype=np.float64)
    right = np.array([[-0.1, 0.4]], dtype=np.float64)

    prod_val = (se * matern).covariance(left, right)
    assert np.isclose(prod_val[0, 0], 0.47194768569433471, atol=1e-12)

    lin = Kernel.linear([0.6, 1.2], [0.1, -0.3])
    cst = Kernel.constant(0.9, 2)
    dist_lhs = se * (matern + lin) + 0.5 * cst
    dist_rhs = se * matern + se * lin + cst * 0.5
    pts = np.array([[0.1, -0.2], [-0.3, 0.4], [0.5, 0.1]], dtype=np.float64)
    assert np.allclose(
        dist_lhs.joint_covariance(pts), dist_rhs.joint_covariance(pts), atol=1e-12
    )

    active0 = Kernel.active_dims([0], Kernel.squared_exponential([0.8], 1.3), 2)
    assert active0.covariance(left, right, 1, -1)[0, 0] == 0.0


def test_prior_means_koh_and_posterior_committee() -> None:
    poe_m, poe_v = product_of_experts([1.0, 3.0], [1.0, 1.0])
    assert np.isclose(poe_m, 2.0) and np.isclose(poe_v, 0.5)

    gpoe_m, gpoe_v = generalized_product_of_experts(
        [1.0, 3.0], [1.0, 1.0], [0.25, 0.75]
    )
    assert np.isclose(gpoe_m, 2.5) and np.isclose(gpoe_v, 1.0)

    bcm_m, bcm_v = bayesian_committee_machine([1.0, 3.0], [0.5, 0.5], 2.0, 1.0)
    rbcm_m, rbcm_v = robust_bayesian_committee_machine(
        [1.0, 3.0], [0.5, 0.5], 2.0, 1.0, [1.0, 1.0]
    )
    assert np.isclose(bcm_m, rbcm_m) and np.isclose(bcm_v, rbcm_v)

    targets = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    means = np.array(
        [[1.01, 5.0], [1.99, 5.0], [3.02, 5.0], [3.98, 5.0]], dtype=np.float64
    )
    variances = np.full((4, 2), [0.02, 0.05], dtype=np.float64)
    weights = learn_expert_weights(targets, means, variances)
    assert np.isclose(weights.sum(), 1.0)
    assert weights[0] > 0.85

    x_low = np.array(
        [[-0.8, -0.6], [-0.2, 0.3], [0.1, -0.5], [0.5, 0.2], [0.7, -0.4]],
        dtype=np.float64,
    )
    e_low = np.sin(2.0 * x_low[:, 0]) + np.cos(x_low[:, 1])
    x_high = x_low[[0, 2, 4]]
    e_high = 1.5 * e_low[[0, 2, 4]] + 0.2

    koh = KennedyOHaganModel(
        low_kernel=KohKernelFamily.SquaredExponential,
        discrepancy_kernel=KohKernelFamily.Matern52,
        ard=True,
        learn_rho=True,
    )
    koh.fit_scalar(x_low, e_low, x_high, e_high, optimize=True)
    pred_m, pred_v = koh.predict_scalar(x_high)
    assert np.allclose(pred_m, e_high, atol=1e-2)
    assert np.all(pred_v >= 0.0)

    atoms = AtomsConfiguration()
    atoms.positions = np.array([[0.0, 0.0, 0.0, 1.15, 0.0, 0.0]], dtype=np.float64)
    atoms.is_frozen = np.array([[0, 0]], dtype=np.uint8)
    atoms.id = np.array([[0, 1]], dtype=np.uint64)
    atoms.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
    initialize_atoms_config(
        atoms,
        np.array([0, 0], dtype=np.uint32),
        atoms.positions,
        0.0,
        1,
    )

    gp = GaussianProcessRegression()
    gp.initialize(default_gpr_parameters(), atoms)
    Prior.mean_rgpot("lj", 1.0).apply(gp)
    obs = Observation()
    obs.R = np.array(
        [[0.0, 0.0, 0.0, 1.10, 0.0, 0.0], [0.0, 0.0, 0.0, 1.25, 0.0, 0.0]],
        dtype=np.float64,
    )
    obs.E = np.array([[-0.8], [-0.95]], dtype=np.float64)
    obs.G = np.array(
        [[-1.2, 0.0, 0.0, 1.2, 0.0, 0.0], [0.4, 0.0, 0.0, -0.4, 0.0, 0.0]],
        dtype=np.float64,
    )
    gp.optimize(obs)

    committee = PosteriorCommittee(ExpertMergeRule.RBCM)
    committee.add_expert(gp)
    e_c, g_c, ev_c, gv_c = committee.predict(
        np.array([0.0, 0.0, 0.0, 1.18, 0.0, 0.0], dtype=np.float64)
    )
    assert np.isfinite(e_c) and ev_c > 0.0
    assert g_c.shape == (6,) and gv_c.shape == (6,)

    gp_empty = GaussianProcessRegression()
    with pytest.raises(ValueError):
        apply_prior_merge("hierarchical", gp_empty)
