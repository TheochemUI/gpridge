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
    PotentialWrapper,
    Prior,
    PriorExpr,
    apply_prior_merge,
    bayesian_committee_machine,
    generalized_product_of_experts,
    initialize_atoms_config,
    learn_expert_weights,
    prior_evaluations,
    product_of_experts,
    reset_oracle_evaluations,
    robust_bayesian_committee_machine,
)
from gpr_optim.errors import InvalidArgumentError, UnsupportedError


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


# Shared cross-binding fixture: mirrors the C tests in
# tests/gpr/capi/CapiPriorAlgebraTest.cpp (atoms_simple(2), sigma2 = 1e-8,
# library defaults otherwise). The pinned doubles are the C++ reference
# implementation's output captured from the same build.

FIXTURE_R = np.array(
    [[0.0, 0.0, 0.0, 1.10, 0.0, 0.0], [0.0, 0.0, 0.0, 1.25, 0.0, 0.0]],
    dtype=np.float64,
)
FIXTURE_E = np.array([[-0.8], [-0.95]], dtype=np.float64)
FIXTURE_G = np.array(
    [[-1.2, 0.0, 0.0, 1.2, 0.0, 0.0], [0.4, 0.0, 0.0, -0.4, 0.0, 0.0]],
    dtype=np.float64,
)
FIXTURE_QUERY = np.array([0.0, 0.0, 0.0, 1.18, 0.0, 0.0], dtype=np.float64)
FIXTURE_FAR_QUERY = np.array([0.0, 0.0, 0.0, 50.0, 0.0, 0.0], dtype=np.float64)
WITH_KERNEL_ENERGY = -0.85619093413502512
WITH_KERNEL_GRADIENT0 = 1.6728549007147691
WITH_KERNEL_GRADIENT3 = -1.6786576542746396
SE_KERNEL_ENERGY = -0.86254988899732377


def _predict(
    gp: GaussianProcessRegression, query: np.ndarray
) -> tuple[float, np.ndarray]:
    energies, gradients = gp.predict(np.asfortranarray(query.reshape(1, -1)))
    return float(np.asarray(energies).reshape(-1)[0]), np.asarray(gradients).reshape(-1)


def _fixture_atoms() -> AtomsConfiguration:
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
    return atoms


def _fixture_gp(prior: PriorExpr | None = None) -> GaussianProcessRegression:
    params = default_gpr_parameters()
    # The C API maps config.sigma2 onto both gp_sigma2 and sigma2.
    params["gp_sigma2"] = 1e-8
    params["sigma2"] = 1e-8
    gp = GaussianProcessRegression()
    atoms = _fixture_atoms()
    gp.initialize(params, atoms)
    if prior is not None:
        prior.apply(gp)
    obs = Observation()
    obs.R = FIXTURE_R
    obs.E = FIXTURE_E
    obs.G = FIXTURE_G
    gp.set_hyperparameters(obs, atoms)
    gp.optimize(obs)
    return gp


def test_mean_constant_prior_matches_cpp_reference() -> None:
    gp = _fixture_gp(Prior.mean_constant(-4.25))
    energy, gradient = _predict(gp, FIXTURE_QUERY)
    assert np.isclose(energy, -0.87040865435168646, atol=1e-9)
    assert np.isclose(gradient[0], 1.4084846859597875, atol=1e-9)
    assert np.isclose(gradient[3], -1.4084846859597875, atol=1e-9)

    far_energy, _ = _predict(gp, FIXTURE_FAR_QUERY)
    assert np.isclose(far_energy, -4.25, atol=1e-3)


def test_mean_linear_prior_matches_cpp_reference() -> None:
    slope = np.array([0.25, -0.4, 0.15, -0.25, 0.4, -0.15], dtype=np.float64)
    intercept = -2.3
    r_train = np.array(
        [
            [0.1, 0.2, -0.3, 0.5, -0.1, 0.4],
            [-0.2, 0.3, 0.1, -0.4, 0.2, 0.6],
            [0.3, -0.1, 0.2, 0.1, -0.3, 0.2],
        ],
        dtype=np.float64,
    )
    e_train = (r_train @ slope + intercept).reshape(-1, 1)
    g_train = np.tile(slope, (3, 1))

    params = default_gpr_parameters()
    params["gp_sigma2"] = 1e-8
    params["sigma2"] = 1e-8
    gp = GaussianProcessRegression()
    atoms = _fixture_atoms()
    gp.initialize(params, atoms)
    Prior.mean_linear(list(slope), intercept).apply(gp)
    obs = Observation()
    obs.R = r_train
    obs.E = e_train
    obs.G = g_train
    gp.set_hyperparameters(obs, atoms)
    gp.optimize(obs)

    query = np.array([1.2, -0.8, 0.5, 9.4, -1.1, 0.7], dtype=np.float64)
    energy, gradient = _predict(gp, query)
    assert np.isclose(energy, -4.5, atol=1e-8)
    assert np.allclose(gradient, slope, atol=1e-8)


def test_mean_rgpot_prior_matches_cpp_reference() -> None:
    gp = _fixture_gp(Prior.mean_rgpot("lj", 1.0))
    energy, gradient = _predict(gp, FIXTURE_QUERY)
    assert np.isclose(energy, -0.82280506332880321, atol=1e-9)
    assert np.isclose(gradient[0], 2.2249136732771033, atol=1e-9)
    assert np.isclose(gradient[3], -2.2249136732771033, atol=1e-9)


def test_mean_potential_prior_matches_cpp_reference() -> None:
    def harmonic(
        positions: np.ndarray,
        atomic_numbers: np.ndarray,
        forces: np.ndarray,
        box: np.ndarray,
    ) -> float:
        flat = positions.reshape(-1)
        forces.reshape(-1)[:] = -flat
        return 0.5 * float(flat @ flat)

    pot = PotentialWrapper(harmonic)
    gp = _fixture_gp(Prior.mean_potential(pot, _fixture_atoms(), 1.0))
    energy, gradient = _predict(gp, FIXTURE_QUERY)
    assert np.isclose(energy, -0.86075693516939045, atol=1e-9)
    assert np.isclose(gradient[0], 3.4208118768151627, atol=1e-9)
    assert np.isclose(gradient[3], -2.2408118768151626, atol=1e-9)


def test_with_kernel_composes_prior_and_kernel() -> None:
    se = Kernel.squared_exponential([0.8, 1.1, 0.8, 1.1, 0.8, 1.1], 1.3)
    lin = Kernel.linear([0.3] * 6)
    with_se = Prior.mean_constant(-4.25).with_kernel(se)
    prior = with_se.with_kernel(lin)
    gp = _fixture_gp(prior)
    energy, gradient = _predict(gp, FIXTURE_QUERY)
    # The kernel summands enter the trained covariance, so the posterior
    # moves away from the bare constant-mean value.
    assert abs(energy - -0.87040865435168646) > 1e-3
    assert np.isclose(energy, WITH_KERNEL_ENERGY, rtol=0.0, atol=1e-9)
    assert np.isclose(gradient[0], WITH_KERNEL_GRADIENT0, rtol=0.0, atol=1e-9)
    assert np.isclose(gradient[3], WITH_KERNEL_GRADIENT3, rtol=0.0, atol=1e-9)

    se_energy, _ = _predict(_fixture_gp(with_se), FIXTURE_QUERY)
    assert abs(energy - se_energy) > 1e-6
    assert np.isclose(se_energy, SE_KERNEL_ENERGY, rtol=0.0, atol=1e-9)


def test_apply_rejects_multi_model_priors() -> None:
    gp = GaussianProcessRegression()
    gp.initialize(default_gpr_parameters(), _fixture_atoms())
    lengths = [0.8, 1.1]
    koh = Prior.multifidelity(
        0.6, Kernel.squared_exponential(lengths, 1.3), Kernel.matern52(lengths, 0.7)
    )
    with pytest.raises(UnsupportedError, match="multi-fidelity"):
        koh.apply(gp)
    for name in ("poe", "gpoe", "bcm", "rbcm"):
        with pytest.raises(UnsupportedError, match="expert merges"):
            apply_prior_merge(name, gp)
    with pytest.raises(InvalidArgumentError, match="unknown prior merge"):
        apply_prior_merge("multifidelity-lj", gp)


def test_multifidelity_covariance_matches_cpp_reference() -> None:
    lengths = [0.8, 1.1]
    low = Kernel.squared_exponential(lengths, 1.3)
    delta = Kernel.matern52(lengths, 0.7)
    prior = Prior.multifidelity(0.6, low, delta)
    left = np.array([[0.3, -0.2]], dtype=np.float64)
    right = np.array([[-0.1, 0.4]], dtype=np.float64)

    cov00 = prior.multifidelity_covariance(0, 0, left, left)
    cov01 = prior.multifidelity_covariance(0, 1, left, right)
    cov11 = prior.multifidelity_covariance(1, 1, right, right)
    assert np.isclose(cov00[0, 0], 1.3, atol=1e-12)
    assert np.isclose(cov01[0, 0], 0.59320117384984894, atol=1e-12)
    assert np.isclose(cov11[0, 0], 1.1679999999999999, atol=1e-12)

    # Analytic Kennedy-O'Hagan structure against the kernel algebra.
    k_low_lr = low.covariance(left, right)[0, 0]
    k_low_rr = low.covariance(right, right)[0, 0]
    k_delta_rr = delta.covariance(right, right)[0, 0]
    assert np.isclose(cov01[0, 0], 0.6 * k_low_lr, atol=1e-12)
    assert np.isclose(cov11[0, 0], 0.36 * k_low_rr + k_delta_rr, atol=1e-12)


def test_prior_merge_experts_product_of_experts_reference() -> None:
    mean, variance = product_of_experts([1.0, 3.0], [0.5, 0.5])
    precision = 1.0 / 0.5 + 1.0 / 0.5
    assert np.isclose(variance, 1.0 / precision, atol=1e-12)
    assert np.isclose(mean, (1.0 / 0.5 + 3.0 / 0.5) / precision, atol=1e-12)


def test_prior_evaluations_accounting() -> None:
    reset_oracle_evaluations()
    assert prior_evaluations() == 0
    gp = _fixture_gp(Prior.mean_rgpot("lj", 1.0))
    # Training evaluates the prior surface once per observation and channel.
    assert prior_evaluations() == 6
    _predict(gp, FIXTURE_QUERY)
    assert prior_evaluations() == 7
    reset_oracle_evaluations()


def test_prior_destroy_releases_handle() -> None:
    expr = Prior.mean_constant(-4.25)
    composed = expr.with_kernel(Kernel.squared_exponential([0.8, 1.1], 1.3))
    del expr
    del composed
    # The library stays sound after the handles are gone.
    mean, variance = product_of_experts([1.0, 3.0], [0.5, 0.5])
    assert np.isclose(mean, 2.0) and np.isclose(variance, 0.25)


def test_koh_fit_surface_routes_gradients() -> None:
    slope = [0.4, -0.3]
    surface = Prior.mean_linear(slope, 0.1)
    x_high = np.array(
        [[-0.8, -0.6], [-0.2, 0.3], [0.1, -0.5], [0.5, 0.2], [0.7, -0.4]],
        dtype=np.float64,
    )
    e_high = 1.5 * (x_high @ np.array(slope) + 0.1) + 0.2 * x_high[:, 0]
    g_high = np.tile([1.5 * 0.4 + 0.2, 1.5 * -0.3], (5, 1))

    koh = KennedyOHaganModel()
    koh.fit_surface(surface, _fixture_atoms(), x_high, e_high, g_high)
    e_mean, e_var, g_mean, _ = koh.predict(x_high)
    assert np.allclose(e_mean, e_high, atol=1e-3)
    assert np.allclose(g_mean, g_high, atol=1e-3)
    assert np.all(e_var >= 0.0)

    lengths = [0.8, 1.1]
    se = Kernel.squared_exponential(lengths, 1.0)
    with pytest.raises(InvalidArgumentError, match="surface mean"):
        koh.fit_surface(
            Prior.multifidelity(0.5, se, se), _fixture_atoms(), x_high, e_high
        )


def test_prior_algebra_is_reexported() -> None:
    import gpr_optim
    from gpr_optim import _core

    for name in (
        "ExpertMergeRule",
        "KennedyOHaganModel",
        "Kernel",
        "KernelExpr",
        "KohKernelFamily",
        "PosteriorCommittee",
        "Prior",
        "PriorExpr",
        "apply_prior_merge",
        "learn_expert_weights",
        "product_of_experts",
    ):
        assert getattr(gpr_optim, name) is getattr(_core, name)
        assert name in gpr_optim.__all__


def test_kernel_transforms_through_python() -> None:
    lengths = [0.8, 1.1, 0.9, 0.7, 1.2, 1.0]
    se = Kernel.squared_exponential(lengths, 1.3)
    x = np.array([[0.1, 0.2, -0.1, 1.2, 0.1, 0.0]], dtype=np.float64)
    y = np.array([[0.3, -0.2, 0.4, 1.0, -0.1, 0.2]], dtype=np.float64)

    scaled = se.scale(2.5).covariance(x, y, 0, 3)
    assert np.isclose(scaled[0, 0], 2.5 * se.covariance(x, y, 0, 3)[0, 0], rtol=1e-15)

    warped = Kernel.warp(lambda t: (t, 1.0), se)
    assert np.isclose(
        warped.covariance(x, y, 2, 4)[0, 0], se.covariance(x, y, 2, 4)[0, 0], rtol=1e-14
    )
    pulled = Kernel.change_of_variables(lambda v: (v.copy(), np.eye(6)), 6, se)
    assert np.isclose(
        pulled.covariance(x, y, 1, -1)[0, 0],
        se.covariance(x, y, 1, -1)[0, 0],
        rtol=1e-14,
    )

    # The energy block of the swap-invariant kernel is unchanged when the
    # transposed coordinates 0 and 3 of one argument are exchanged.
    swapped = Kernel.invariant_swap(se, 0, 3, 6)
    x_swapped = x[:, [3, 1, 2, 0, 4, 5]]
    assert np.isclose(
        swapped.covariance(x_swapped, y)[0, 0],
        swapped.covariance(x, y)[0, 0],
        rtol=1e-14,
    )

    # Inverse distances are translation invariant.
    inverse = Kernel.inverse_distance(
        _fixture_atoms(), Kernel.squared_exponential([0.5], 1.0)
    )
    assert np.isclose(
        inverse.covariance(x + 0.37, y)[0, 0],
        inverse.covariance(x, y)[0, 0],
        rtol=1e-13,
    )

    atoms = _fixture_atoms()
    atoms.atomic_nrs = np.array([[18, 10]], dtype=np.int32)
    initialize_atoms_config(
        atoms, np.array([0, 0], dtype=np.uint32), atoms.positions, 0.0, 1
    )
    neon = Kernel.squared_exponential([0.8, 1.1, 0.9], 1.3)
    species = Kernel.species_active_dims(atoms, 10, neon)
    assert np.isclose(
        species.covariance(x, y)[0, 0],
        neon.covariance(x[:, 3:], y[:, 3:])[0, 0],
        rtol=1e-15,
    )

    periodic = Kernel.periodize(
        Kernel.squared_exponential([0.4, 0.4], 1.0),
        [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]],
    )
    points = np.array([[0.1, 0.2], [0.6, -0.1], [1.05, 0.3], [-0.4, 0.0]])
    joint = periodic.joint_covariance(points)
    # The 2-D squared-exponential gradient blocks are themselves symmetric
    # only to rounding, so symmetry is checked at a few ulps of the largest
    # entry.
    ulps = 8.0 * np.finfo(np.float64).eps * np.abs(joint).max()
    assert np.abs(joint - joint.T).max() <= ulps
    assert np.linalg.eigvalsh(joint).min() >= -1e-12 * np.abs(joint).max()


def test_koh_rho_reports_the_fixed_coefficient() -> None:
    koh = KennedyOHaganModel(learn_rho=False, rho=0.75)
    assert koh.rho == 0.75
