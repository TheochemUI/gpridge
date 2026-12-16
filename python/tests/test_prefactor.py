# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Batched posterior derivatives and harmonic (Vineyard) prefactors.

The surfaces are analytic: a harmonic diatomic, a symmetric Eckart barrier
and Muller-Brown written in the three distances of a turned triatomic (the
same constructions as tests/gpr/capi/CapiHarmonicPrefactorTest.cpp), and
the C API's Lennard-Jones potential. Oracle call counts are pinned.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import gpridge
from gpridge import (
    DerivativeOptions,
    DerivativeStatus,
    EnergyUnit,
    HtstKind,
    HtstMode,
    HtstOptions,
    HtstPoint,
    HtstSource,
    HtstStatus,
    LengthUnit,
    htst_half,
    htst_half_from_hessian,
    htst_ln_prefactor,
    potential_lj,
    potential_muller_brown,
    request_prefactor,
    search_prefactor,
)
from gpridge.errors import (
    InvalidArgumentError,
    NotTrainedError,
    OracleError,
    OutOfSupportError,
    UnitMismatchError,
    UnsupportedError,
)

TWO_PI = 2.0 * math.pi
PAIRS = ((0, 1), (0, 2), (1, 2))
ECKART_OFFSET = np.array([2.0, 2.0, 2.0])
ECKART_V0, ECKART_A, ECKART_K = 1.0, 0.3, 4.0
MB_OFFSET = np.array([2.0, 1.0, 2.5])
MB_MINIMUM = np.array([-0.558223634633024, 1.441725841804669, 0.0])
MB_SADDLE = np.array([-0.822001558732732, 0.624312802814871, 0.0])
MB_PRODUCT = np.array([0.623499404930877, 0.028037758250828, 0.0])


def _rotation(angle, axis):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    k = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * k @ k


TURN = _rotation(0.4, (1.0, 2.0, 2.0))


def triatomic(offset, q):
    r01, r02, r12 = np.asarray(q) + offset
    c = (r01 * r01 + r02 * r02 - r12 * r12) / (2.0 * r01 * r02)
    atoms = np.array(
        [
            [0.1, -0.2, 0.3],
            [0.1 + r01, -0.2, 0.3],
            [0.1 + r02 * c, -0.2 + r02 * math.sqrt(1.0 - c * c), 0.3],
        ]
    )
    return (atoms @ TURN.T).reshape(9)


def distance_jacobian(x):
    p = x.reshape(3, 3)
    jac = np.zeros((3, 9))
    for row, (i, j) in enumerate(PAIRS):
        u = (p[j] - p[i]) / np.linalg.norm(p[j] - p[i])
        jac[row, 3 * j : 3 * j + 3] = u
        jac[row, 3 * i : 3 * i + 3] = -u
    return jac


def eckart_internal(q):
    s = 1.0 / math.cosh(q[0] / ECKART_A)
    e = ECKART_V0 * s * s + 0.5 * ECKART_K * (q[1] ** 2 + q[2] ** 2)
    g = np.array(
        [
            -2.0 * ECKART_V0 * s * s * math.tanh(q[0] / ECKART_A) / ECKART_A,
            ECKART_K * q[1],
            ECKART_K * q[2],
        ]
    )
    return e, g


def muller_brown_internal(q):
    e, g2 = potential_muller_brown(np.asarray(q[:2]))
    return 1e-2 * (e + 50.0 * q[2] ** 2), 1e-2 * np.array([g2[0], g2[1], 100.0 * q[2]])


class Counted:
    """A triatomic oracle (x -> (energy, gradient)) that counts its calls."""

    def __init__(self, internal, offset):
        self.internal = internal
        self.offset = offset
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        x = np.asarray(x)
        p = x.reshape(3, 3)
        q = np.array([np.linalg.norm(p[j] - p[i]) for i, j in PAIRS]) - self.offset
        e, gq = self.internal(q)
        return float(e), distance_jacobian(x).T @ gq


def atoms_config(n_atoms):
    cfg = gpridge.AtomsConfiguration()
    cfg.positions = np.zeros((1, 3 * n_atoms))
    cfg.is_frozen = np.zeros((1, n_atoms), dtype=np.uint8)
    cfg.id = np.arange(n_atoms, dtype=np.uint32).reshape(1, n_atoms)
    cfg.atomic_nrs = np.full((1, n_atoms), 18, dtype=np.int32)
    gpridge.initialize_atoms_config(
        cfg, np.zeros(n_atoms, dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )
    return cfg


def fit(oracle, points, hssvd=True):
    obs = gpridge.Observation()
    rows = [oracle(x) for x in points]
    obs.R = np.array(points)
    obs.E = np.array([[e] for e, _ in rows])
    obs.G = np.array([g for _, g in rows])
    oracle.calls = 0
    params = gpridge.default_gpr_parameters()
    params["max_iter"] = 60
    params["report_level"] = 0
    cfg = atoms_config(len(points[0]) // 3)
    gp = gpridge.GaussianProcessRegression()
    gp.initialize(params, cfg)
    gp.set_hssvd_backend(hssvd)
    gp.set_hyperparameters(obs, cfg)
    gp.optimize(obs)
    return gp, obs


def grid(offset, q0, h):
    return [
        triatomic(offset, np.asarray(q0) + h * np.array([i, j, k]))
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        for k in (-1, 0, 1)
    ]


@pytest.fixture(autouse=True)
def default_prefactor_request():
    request_prefactor()
    yield
    request_prefactor()


# ------------------------------------------------- analytic Hessian halves


def test_diatomic_stretch_is_the_only_vibration():
    k, m1, m2 = 3.0, 1.0, 4.0
    mu = m1 * m2 / (m1 + m2)
    x = np.array([0.0, 0.0, 0.0, 1.5, 0.0, 0.0])
    hessian = np.zeros((6, 6))
    hessian[0, 0] = hessian[3, 3] = k
    hessian[0, 3] = hessian[3, 0] = -k
    masses = np.array([m1, m2])
    half = htst_half_from_hessian(hessian, x, HtstKind.MINIMUM, masses=masses)
    assert half.status == HtstStatus.OK
    assert half.source == HtstSource.MEASURED
    assert half.struct_size > 0
    assert (half.n_projected, half.n_modes, half.n_negative) == (5, 1, 0)
    assert half.oracle_calls == 0
    assert half.converged
    assert half.ln_sum_std == 0.0
    nu = math.sqrt(k / mu) / TWO_PI
    assert half.ln_sum == pytest.approx(math.log(nu), abs=1e-12)
    assert half.frequencies[0] == pytest.approx(nu, rel=1e-12)
    assert np.all(half.frequencies[1:] == 0.0)

    options = HtstOptions()
    options.omega_scale = gpridge.HTST_OMEGA_EV_ANGSTROM_AMU
    scaled = htst_half_from_hessian(
        hessian, x, HtstKind.MINIMUM, options=options, masses=masses
    )
    assert scaled.ln_sum == pytest.approx(
        half.ln_sum + math.log(gpridge.HTST_OMEGA_EV_ANGSTROM_AMU), abs=1e-12
    )


def test_saddle_index_and_vineyard_ratio():
    options = HtstOptions()
    options.project_translation = False
    options.project_rotation = False
    x = np.array([0.2, -0.1, 0.4])
    saddle = htst_half_from_hessian(
        np.diag([-2.0, 3.0, 5.0]), x, HtstKind.SADDLE, options=options
    )
    minimum = htst_half_from_hessian(
        np.diag([1.0, 3.0, 5.0]), x, HtstKind.MINIMUM, options=options
    )
    assert saddle.status == HtstStatus.OK
    assert (saddle.n_negative, saddle.n_modes) == (1, 2)
    assert saddle.imaginary_frequency == pytest.approx(
        math.sqrt(2.0) / TWO_PI, abs=1e-15
    )
    assert saddle.frequencies[0] == pytest.approx(-math.sqrt(2.0) / TWO_PI, abs=1e-15)
    ln_nu, ln_nu_std = htst_ln_prefactor(minimum, saddle)
    assert ln_nu == pytest.approx(math.log(1.0 / TWO_PI), abs=1e-14)
    assert ln_nu_std == 0.0
    with pytest.raises(InvalidArgumentError):
        htst_ln_prefactor(saddle, minimum)
    wrong = htst_half_from_hessian(
        np.diag([-2.0, 3.0, 5.0]), x, HtstKind.MINIMUM, options=options
    )
    assert wrong.status == HtstStatus.WRONG_INDEX
    assert math.isfinite(wrong.ln_sum)
    with pytest.raises(InvalidArgumentError):
        htst_ln_prefactor(wrong, saddle)


def test_ln_prefactor_refuses_halves_of_different_omega_scale():
    native = HtstOptions()
    native.project_translation = False
    native.project_rotation = False
    scaled = HtstOptions()
    scaled.project_translation = False
    scaled.project_rotation = False
    scaled.omega_scale = gpridge.HTST_OMEGA_EV_ANGSTROM_AMU
    x = np.array([0.2, -0.1, 0.4])
    saddle_h = np.diag([-2.0, 3.0, 5.0])
    minimum_h = np.diag([1.0, 3.0, 5.0])
    minimum = htst_half_from_hessian(minimum_h, x, HtstKind.MINIMUM, options=scaled)
    saddle = htst_half_from_hessian(saddle_h, x, HtstKind.SADDLE, options=native)
    assert minimum.omega_scale == gpridge.HTST_OMEGA_EV_ANGSTROM_AMU
    assert saddle.omega_scale == 1.0
    with pytest.raises(UnitMismatchError, match="omega_scale") as raised:
        htst_ln_prefactor(minimum, saddle)
    assert raised.value.status == -13
    assert raised.value.status_name == "GPR_ERR_UNIT_MISMATCH"

    native_ln_nu, _ = htst_ln_prefactor(
        htst_half_from_hessian(minimum_h, x, HtstKind.MINIMUM, options=native), saddle
    )
    scaled_saddle = htst_half_from_hessian(saddle_h, x, HtstKind.SADDLE, options=scaled)
    ln_nu, _ = htst_ln_prefactor(minimum, scaled_saddle)
    assert ln_nu == pytest.approx(
        native_ln_nu + math.log(gpridge.HTST_OMEGA_EV_ANGSTROM_AMU), abs=1e-12
    )


def _diagonal_half(eigenvalues, omega_scale, kind=HtstKind.MINIMUM):
    options = HtstOptions()
    options.project_translation = False
    options.project_rotation = False
    options.omega_scale = omega_scale
    return htst_half_from_hessian(
        np.diag(eigenvalues), np.array([0.2, -0.1, 0.4]), kind, options=options
    )


@pytest.mark.parametrize(
    "eigenvalues, omega_scale, kind, reason",
    [
        ([1e300, 2e300, 4e300], 1e200, HtstKind.MINIMUM, "overflows"),
        ([-1e300, 1e296, 2e296], 1e160, HtstKind.SADDLE, "overflows"),
        ([1e10, 2e10, 4e10], 1e308, HtstKind.MINIMUM, "overflows"),
        ([1e-300, 2e-300, 4e-300], 1e-300, HtstKind.MINIMUM, "underflows"),
        ([1e-300, 2e-300, 4e-300], 1e-160, HtstKind.MINIMUM, "underflows"),
        ([3e-320, 5e-320, 7e-320], 1.0, HtstKind.MINIMUM, "subnormal"),
    ],
)
def test_unrepresentable_spectra_are_unavailable(
    eigenvalues, omega_scale, kind, reason
):
    half = _diagonal_half(eigenvalues, omega_scale, kind)
    assert half.status == HtstStatus.UNAVAILABLE
    assert reason in half.message
    assert math.isfinite(half.ln_sum)
    assert math.isfinite(half.imaginary_frequency)
    assert np.all(np.isfinite(half.frequencies))


def test_extreme_but_representable_spectra_stay_exact():
    for eigenvalues, omega_scale in (
        ([1e300, 2e300, 4e300], 1e-200),
        ([1e-300, 2e-300, 4e-300], 1e200),
    ):
        half = _diagonal_half(eigenvalues, omega_scale)
        assert half.status == HtstStatus.OK
        expected = sum(
            0.5 * math.log(value) - math.log(TWO_PI) + math.log(omega_scale)
            for value in eigenvalues
        )
        assert half.ln_sum == pytest.approx(expected, rel=1e-12)


def test_subnormal_omega_scale_and_masses_are_invalid():
    with pytest.raises(InvalidArgumentError):
        _diagonal_half([1.0, 3.0, 5.0], 1e-310)
    options = HtstOptions()
    options.omega_scale = 1e-310
    with pytest.raises(InvalidArgumentError):
        request_prefactor(options)
    with pytest.raises(InvalidArgumentError):
        htst_half_from_hessian(
            np.diag([1.0, 3.0, 5.0]),
            np.array([0.2, -0.1, 0.4]),
            HtstKind.MINIMUM,
            masses=np.array([1e-310]),
        )


def test_options_defaults_and_argument_errors():
    options = HtstOptions()
    assert options.enabled
    assert options.mode == HtstMode.REFINED
    assert options.project_translation and options.project_rotation
    assert options.max_measured == 0
    assert (options.omega_scale, options.tolerance, options.fd_step) == (
        1.0,
        1e-3,
        1e-3,
    )
    assert options.variance_step == 0.0
    derivative = DerivativeOptions()
    assert derivative.energy_unit == EnergyUnit.NATIVE
    assert derivative.length_unit == LengthUnit.NATIVE
    assert not derivative.project_rigid
    assert derivative.max_energy_std == 0.0 and derivative.variance_step == 0.0

    x = np.zeros(3)
    with pytest.raises(InvalidArgumentError):
        htst_half_from_hessian(np.eye(2), x, HtstKind.MINIMUM)
    bad = HtstOptions()
    bad.tolerance = 0.0
    with pytest.raises(InvalidArgumentError):
        htst_half_from_hessian(np.eye(3), x, HtstKind.MINIMUM, options=bad)
    with pytest.raises(InvalidArgumentError):
        htst_half_from_hessian(np.eye(3), x, HtstKind.MINIMUM, masses=np.array([-1.0]))
    with pytest.raises(InvalidArgumentError):
        htst_half(x, HtstKind.MINIMUM)
    surrogate = HtstOptions()
    surrogate.mode = HtstMode.SURROGATE
    with pytest.raises(InvalidArgumentError):
        htst_half(x, HtstKind.MINIMUM, options=surrogate)
    with pytest.raises(NotTrainedError):
        htst_half(
            x,
            HtstKind.MINIMUM,
            model=gpridge.GaussianProcessRegression(),
            options=surrogate,
        )
    with pytest.raises(InvalidArgumentError):
        request_prefactor(bad)


# ------------------------------------------------- refined vs measured


def test_eckart_saddle_refined_matches_measured_and_analytic():
    oracle = Counted(eckart_internal, ECKART_OFFSET)
    x = triatomic(ECKART_OFFSET, np.zeros(3))
    gp, _ = fit(oracle, grid(ECKART_OFFSET, np.zeros(3), 0.06))

    jac = distance_jacobian(x)
    curvature = np.diag([-2.0 * ECKART_V0 / ECKART_A**2, ECKART_K, ECKART_K])
    exact = htst_half_from_hessian(jac.T @ curvature @ jac, x, HtstKind.SADDLE)
    assert exact.status == HtstStatus.OK
    assert (exact.n_projected, exact.n_modes) == (6, 2)

    measured_options = HtstOptions()
    measured_options.mode = HtstMode.MEASURED
    measured = htst_half(x, HtstKind.SADDLE, oracle=oracle, options=measured_options)
    assert oracle.calls == 18
    assert measured.oracle_calls == 18
    # Every vibrational mode (two real, one imaginary) is a measured direction.
    assert measured.n_measured == 3 and sum(measured.measured) == 3
    assert measured.ln_sum == pytest.approx(exact.ln_sum, abs=1e-5)

    oracle.calls = 0
    refined = htst_half(x, HtstKind.SADDLE, model=gp, oracle=oracle)
    assert refined.status == HtstStatus.OK
    assert refined.source == HtstSource.REFINED
    assert refined.converged
    assert refined.oracle_calls == oracle.calls == 6
    assert refined.ln_sum == pytest.approx(measured.ln_sum, abs=5e-3)
    assert len(refined.measured) == 9 and sum(refined.measured) == refined.n_measured
    assert refined.n_measured == 3

    surrogate_options = HtstOptions()
    surrogate_options.mode = HtstMode.SURROGATE
    oracle.calls = 0
    surrogate = htst_half(x, HtstKind.SADDLE, model=gp, options=surrogate_options)
    assert oracle.calls == 0
    assert surrogate.source == HtstSource.SURROGATE
    assert surrogate.oracle_calls == 0 and surrogate.n_measured == 0


def test_an_oracle_failure_is_an_oracle_error():
    x = triatomic(ECKART_OFFSET, np.zeros(3))
    options = HtstOptions()
    options.mode = HtstMode.MEASURED

    def raising(_):
        raise RuntimeError("surface unavailable")

    with pytest.raises(OracleError, match="surface unavailable"):
        htst_half(x, HtstKind.SADDLE, oracle=raising, options=options)
    with pytest.raises(OracleError):
        htst_half(
            x,
            HtstKind.SADDLE,
            oracle=lambda _: (0.0, np.full(9, np.nan)),
            options=options,
        )


# ------------------------------------------------- posterior derivatives


@pytest.fixture(scope="module")
def eckart_model():
    oracle = Counted(eckart_internal, ECKART_OFFSET)
    gp, obs = fit(oracle, grid(ECKART_OFFSET, np.zeros(3), 0.06))
    points = np.array(
        [
            triatomic(ECKART_OFFSET, np.zeros(3)),
            triatomic(ECKART_OFFSET, np.array([0.03, -0.02, 0.01])),
        ]
    )
    return gp, obs, points


def test_mean_hessians_and_actions_are_the_exact_mean_derivatives(eckart_model):
    gp, _, points = eckart_model
    hessians, residuals, report = gp.mean_hessian_batch(points, residuals=True)
    assert hessians.shape == (2, 9, 9)
    assert residuals.shape == (2, 6)
    assert report.ok() and report.status == DerivativeStatus.OK
    assert report.n_points == 2 and not report.projected
    assert report.struct_size > 0
    for b in range(2):
        np.testing.assert_array_equal(hessians[b], hessians[b].T)
        np.testing.assert_allclose(
            hessians[b], gp.predict_hessian(points[b]), rtol=0.0, atol=1e-10
        )

    vectors = np.random.default_rng(3).normal(size=(2, 4, 9))
    actions, action_report = gp.mean_hessian_action_batch(points, vectors)
    assert action_report.ok()
    assert actions.shape == (2, 4, 9)
    for b in range(2):
        expected = vectors[b] @ hessians[b]
        scale = np.max(np.abs(expected))
        np.testing.assert_allclose(actions[b], expected, rtol=0.0, atol=1e-12 * scale)

    again, _, _ = gp.mean_hessian_batch(points)
    np.testing.assert_array_equal(again, hessians)

    projected = DerivativeOptions()
    projected.project_rigid = True
    _, _, projected_report = gp.mean_hessian_batch(points, projected, True)
    assert projected_report.projected
    assert projected_report.max_translation_residual < 1e-10

    with pytest.raises(InvalidArgumentError):
        gp.mean_hessian_action_batch(points, vectors[:1])


def test_curvature_and_value_variances(eckart_model):
    gp, _, points = eckart_model
    var_e, var_g, report = gp.posterior_variance_batch(points)
    assert report.ok()
    assert var_e.shape == (2,) and var_g.shape == (2, 9)
    assert np.all(var_e >= 0.0) and np.all(var_g >= 0.0)

    joint, joint_report = gp.posterior_covariance_batch(points)
    assert joint_report.ok()
    assert joint.shape == (20, 20)
    assert np.all(np.isfinite(joint))
    assert np.array_equal(joint, joint.T)

    e = np.zeros((2, 1, 9))
    e[:, 0, 3] = 1.0
    covariance, cov_report = gp.hessian_bilinear_covariance(points, e, e)
    assert cov_report.ok()
    assert covariance.shape == (2, 1, 1)
    weights = np.zeros((2, 9, 9))
    weights[:, 3, 3] = 1.0
    trace, trace_report = gp.hessian_trace_variance(points, weights)
    assert trace_report.ok()
    np.testing.assert_allclose(trace, covariance[:, 0, 0], rtol=1e-10, atol=0.0)
    assert np.all(trace >= 0.0)


def test_out_of_support_points_fail_closed(eckart_model):
    gp, _, points = eckart_model
    # A rigid translation is not far for an inverse-distance kernel; a
    # stretched triangle is.
    queries = np.array(
        [points[0], triatomic(ECKART_OFFSET, np.array([1.5, 1.0, -0.8]))]
    )
    var_e, _, report = gp.posterior_variance_batch(queries)
    near_std, far_std = np.sqrt(var_e)
    assert report.max_energy_std_point == 1
    assert report.max_energy_std == pytest.approx(far_std, rel=1e-12)
    assert far_std > 10.0 * near_std
    options = DerivativeOptions()
    options.max_energy_std = 2.0 * near_std
    with pytest.raises(OutOfSupportError) as raised:
        gp.mean_hessian_batch(queries, options)
    report = raised.value.report
    assert isinstance(raised.value, ValueError)
    assert raised.value.status == -12
    assert report.status == DerivativeStatus.OUT_OF_SUPPORT
    assert report.max_energy_std_point == 1
    assert report.max_energy_std == pytest.approx(far_std, rel=1e-12)
    with pytest.raises(OutOfSupportError):
        gp.posterior_variance_batch(queries, options)
    hessians, _, inside = gp.mean_hessian_batch(queries[:1], options)
    assert inside.ok() and hessians.shape == (1, 9, 9)


def test_untrained_models_raise_not_trained():
    gp = gpridge.GaussianProcessRegression()
    with pytest.raises(NotTrainedError):
        gp.mean_hessian_batch(np.zeros((1, 6)))
    with pytest.raises(NotTrainedError):
        gp.posterior_variance_batch(np.zeros((1, 6)))


def test_condition_fixed_matches_a_fixed_hyperparameter_append():
    # The Cholesky backend borders its factor, as append_fixed does; the
    # HS-SVD refactoring path is pinned against a fresh fit in
    # CapiPosteriorDerivativesTest.
    oracle = Counted(eckart_internal, ECKART_OFFSET)
    points = grid(ECKART_OFFSET, np.zeros(3), 0.06)
    gp, obs = fit(oracle, points, hssvd=False)
    reference, reference_obs = fit(oracle, points, hssvd=False)
    n_before = obs.R.shape[0]
    sigma2 = gp.get_sigma2()
    x_new = triatomic(ECKART_OFFSET, np.array([0.04, 0.03, -0.02]))
    e_new, g_new = oracle(x_new)
    added = gpridge.Observation()
    added.R = x_new[None, :]
    added.E = np.array([[e_new]])
    added.G = g_new[None, :]
    queries = np.array([x_new, triatomic(ECKART_OFFSET, np.array([-0.05, 0.02, 0.04]))])
    var_before, _, _ = gp.posterior_variance_batch(queries)
    energy, gradient, var_e, var_g, report = gp.condition_fixed(obs, added, queries)
    assert report.ok()
    assert report.factor_appended == 1
    assert obs.R.shape[0] == n_before + 1
    assert gp.get_sigma2() == sigma2
    assert var_e[0] < var_before[0]
    assert var_g.shape == (2, 9)

    reference.append_fixed(reference_obs, added)
    e_ref, g_ref = reference.predict(queries)
    ve_ref, vg_ref, _ = reference.posterior_variance_batch(queries)
    np.testing.assert_allclose(energy, np.ravel(e_ref), rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(gradient, g_ref, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(var_e, ve_ref, rtol=1e-8, atol=1e-16)
    np.testing.assert_allclose(var_g, vg_ref, rtol=1e-8, atol=1e-16)


def _sympy_eckart_internal_hessian(q0):
    import sympy as sp

    q0_s, q1_s, q2_s = sp.symbols("q0 q1 q2", real=True)
    v_eckart = ECKART_V0 / sp.cosh(q0_s / ECKART_A) ** 2 + 0.5 * ECKART_K * (
        q1_s**2 + q2_s**2
    )
    h_sym = sp.hessian(v_eckart, (q0_s, q1_s, q2_s)).subs(
        {q0_s: float(q0[0]), q1_s: float(q0[1]), q2_s: float(q0[2])}
    )
    return np.array(h_sym, dtype=float)


def _sympy_muller_brown_internal_hessian(q0, scale=1e-2):
    import sympy as sp

    x, y, z = sp.symbols("x y z", real=True)
    a = (-200.0, -100.0, -170.0, 15.0)
    aa = (-1.0, -1.0, -6.5, 0.7)
    b = (0.0, 0.0, 11.0, 0.6)
    cc = (-10.0, -10.0, -6.5, 0.7)
    x0 = (1.0, 0.0, -0.5, -1.0)
    y0 = (0.0, 0.5, 1.5, 1.0)
    v_mb = scale * (
        sum(
            a[k]
            * sp.exp(
                aa[k] * (x - x0[k]) ** 2
                + b[k] * (x - x0[k]) * (y - y0[k])
                + cc[k] * (y - y0[k]) ** 2
            )
            for k in range(4)
        )
        + 50.0 * z**2
    )
    h_sym = sp.hessian(v_mb, (x, y, z)).subs(
        {x: float(q0[0]), y: float(q0[1]), z: float(q0[2])}
    )
    return np.array(h_sym, dtype=float)


def test_condition_fixed_hessian_and_hvp_on_eckart_and_muller_brown_rgpot():
    # 1. Analytic Eckart saddle vs SymPy Hessian (both exact matrix and HVP callback),
    # plus fail-before checks for invalid shape, non-finite, and asymmetric inputs.
    eckart_oracle = Counted(eckart_internal, ECKART_OFFSET)
    x_eckart = triatomic(ECKART_OFFSET, np.zeros(3))
    gp_h, obs_h = fit(eckart_oracle, grid(ECKART_OFFSET, np.zeros(3), 0.08))
    gp_hvp, obs_hvp = fit(eckart_oracle, grid(ECKART_OFFSET, np.zeros(3), 0.08))
    n_before = obs_h.R.shape[0]

    jac_eckart = distance_jacobian(x_eckart)
    h_eckart = jac_eckart.T @ _sympy_eckart_internal_hessian(np.zeros(3)) @ jac_eckart
    e0, g0 = eckart_oracle(x_eckart)
    added = gpridge.Observation()
    added.R = x_eckart[None, :]
    added.E = np.array([[e0]])
    added.G = g0[None, :]
    queries = x_eckart[None, :]

    # Fail-before: wrong Hessian shape.
    with pytest.raises(InvalidArgumentError):
        gp_h.condition_fixed(obs_h, added, queries, hessian=np.eye(8))
    assert obs_h.R.shape[0] == n_before

    # Fail-before: both hessian and hvp provided.
    with pytest.raises(InvalidArgumentError):
        gp_h.condition_fixed(
            obs_h, added, queries, hessian=h_eckart, hvp=lambda v: h_eckart @ v
        )
    assert obs_h.R.shape[0] == n_before

    # Fail-before: n_new != 1 when hessian/hvp is supplied.
    two_rows = gpridge.Observation()
    two_rows.R = np.vstack([x_eckart, x_eckart])
    two_rows.E = np.array([[e0], [e0]])
    two_rows.G = np.vstack([g0, g0])
    with pytest.raises(InvalidArgumentError):
        gp_h.condition_fixed(obs_h, two_rows, queries, hessian=h_eckart)
    assert obs_h.R.shape[0] == n_before

    # Fail-before: non-finite Hessian.
    h_nan = h_eckart.copy()
    h_nan[0, 0] = np.nan
    with pytest.raises(InvalidArgumentError):
        gp_h.condition_fixed(obs_h, added, queries, hessian=h_nan)
    assert obs_h.R.shape[0] == n_before

    # Fail-before: asymmetric Hessian and asymmetric HVP.
    h_asym = h_eckart.copy()
    h_asym[0, 1] += 0.5
    with pytest.raises(InvalidArgumentError):
        gp_h.condition_fixed(obs_h, added, queries, hessian=h_asym)
    assert obs_h.R.shape[0] == n_before
    with pytest.raises(InvalidArgumentError):
        gp_h.condition_fixed(obs_h, added, queries, hvp=lambda v: h_asym @ v)
    assert obs_h.R.shape[0] == n_before

    # Fail-before: HVP callback raising a Python exception chains its cause.
    def raising_hvp(_v):
        raise RuntimeError("hvp boom")

    with pytest.raises(OracleError, match="hvp boom") as exc_info:
        gp_hvp.condition_fixed(obs_hvp, added, queries, hvp=raising_hvp)
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert str(exc_info.value.__cause__) == "hvp boom"
    assert not isinstance(exc_info.value, InvalidArgumentError)
    assert obs_hvp.R.shape[0] == n_before

    # Valid exact SymPy Hessian and HVP callback succeed and drive Vineyard prefactor.
    gp_h.condition_fixed(obs_h, added, queries, hessian=h_eckart)
    gp_hvp.condition_fixed(obs_hvp, added, queries, hvp=lambda v: h_eckart @ v)
    assert obs_h.R.shape[0] == n_before + 1
    assert obs_hvp.R.shape[0] == n_before + 1

    exact_eckart = htst_half_from_hessian(h_eckart, x_eckart, HtstKind.SADDLE)
    for model in (gp_h, gp_hvp):
        eckart_oracle.calls = 0
        half = htst_half(x_eckart, HtstKind.SADDLE, model=model)
        assert eckart_oracle.calls == 0
        assert half.source == HtstSource.CONDITIONED
        assert half.oracle_calls == 0
        assert half.ln_sum_std == 0.0
        assert half.ln_sum == pytest.approx(exact_eckart.ln_sum, abs=1e-14)
        assert half.imaginary_frequency == pytest.approx(
            exact_eckart.imaginary_frequency, abs=1e-14
        )
        np.testing.assert_allclose(
            half.frequencies, exact_eckart.frequencies, atol=1e-14
        )

    gp_hvp.set_noise_sigma2(2e-3)
    after_noise = htst_half(x_eckart, HtstKind.SADDLE, model=gp_hvp)
    assert after_noise.source == HtstSource.CONDITIONED
    assert after_noise.ln_sum == pytest.approx(exact_eckart.ln_sum, abs=1e-14)

    # 2. Muller-Brown via rgpot (`gpridge.from_rgpot`) at minimum and saddle vs SymPy Hessian.
    mb_oracle = Counted(muller_brown_internal, MB_OFFSET)

    def mb_rgpot_surface(positions, atomic_numbers, cell):
        e, g = mb_oracle(np.asarray(positions, dtype=float).reshape(9))
        return float(e), (-g).reshape(3, 3)

    mb_pot = gpridge.from_rgpot(mb_rgpot_surface)
    z3 = np.ones(3, dtype=np.int32)
    box = np.diag([20.0, 20.0, 20.0])

    x_min = triatomic(MB_OFFSET, MB_MINIMUM)
    x_sad = triatomic(MB_OFFSET, MB_SADDLE)
    gp_min, obs_min = fit(mb_oracle, grid(MB_OFFSET, MB_MINIMUM, 0.06))
    gp_sad, obs_sad = fit(mb_oracle, grid(MB_OFFSET, MB_SADDLE, 0.06))

    e_min, f_min = mb_pot.force(x_min.reshape(3, 3), z3, box)
    e_sad, f_sad = mb_pot.force(x_sad.reshape(3, 3), z3, box)
    obs_add_min = gpridge.Observation()
    obs_add_min.R = x_min[None, :]
    obs_add_min.E = np.array([[e_min]])
    obs_add_min.G = (-f_min.reshape(9))[None, :]
    obs_add_sad = gpridge.Observation()
    obs_add_sad.R = x_sad[None, :]
    obs_add_sad.E = np.array([[e_sad]])
    obs_add_sad.G = (-f_sad.reshape(9))[None, :]

    jac_min = distance_jacobian(x_min)
    jac_sad = distance_jacobian(x_sad)
    h_mb_min = jac_min.T @ _sympy_muller_brown_internal_hessian(MB_MINIMUM) @ jac_min
    h_mb_sad = jac_sad.T @ _sympy_muller_brown_internal_hessian(MB_SADDLE) @ jac_sad

    gp_min.condition_fixed(obs_min, obs_add_min, x_min[None, :], hessian=h_mb_min)
    gp_sad.condition_fixed(
        obs_sad, obs_add_sad, x_sad[None, :], hvp=lambda v: h_mb_sad @ v
    )

    half_min = htst_half(x_min, HtstKind.MINIMUM, model=gp_min)
    half_sad = htst_half(x_sad, HtstKind.SADDLE, model=gp_sad)
    ref_min = htst_half_from_hessian(h_mb_min, x_min, HtstKind.MINIMUM)
    ref_sad = htst_half_from_hessian(h_mb_sad, x_sad, HtstKind.SADDLE)

    ln_nu, ln_nu_std = htst_ln_prefactor(half_min, half_sad)
    ref_ln_nu, ref_std = htst_ln_prefactor(ref_min, ref_sad)
    assert ln_nu == pytest.approx(ref_ln_nu, abs=1e-14)
    assert ln_nu_std == ref_std == 0.0


# ------------------------------------------------- searches


def test_gp_minimize_reports_its_half_by_default():
    x0 = np.array([0.0, 0.0, 0.0, 1.15, 0.0, 0.0, 0.5, 0.95, 0.05])
    calls = []

    def oracle(x):
        calls.append(1)
        return potential_lj(np.asarray(x), 3)

    config = gpridge.MinimizationConfig()
    config.max_iter = 60
    config.conv_tol = 1e-4
    cfg = atoms_config(3)
    result = gpridge.gp_minimize(oracle, x0, cfg, config)
    assert result.converged
    assert len(calls) == result.oracle_calls
    half = search_prefactor(HtstPoint.REACTANT)
    assert half.source == HtstSource.SURROGATE
    assert half.oracle_calls == 0
    assert half.n_coords == 9
    with pytest.raises(UnsupportedError):
        search_prefactor(HtstPoint.TRANSITION)

    options = HtstOptions()
    options.mode = HtstMode.MEASURED
    request_prefactor(options)
    calls.clear()
    again = gpridge.gp_minimize(oracle, x0, cfg, config)
    measured = search_prefactor(HtstPoint.REACTANT)
    assert again.oracle_calls == result.oracle_calls
    assert measured.source == HtstSource.MEASURED
    assert measured.status == HtstStatus.OK
    assert measured.oracle_calls == 18
    assert len(calls) == again.oracle_calls + 18
    # Equilateral LJ trimer at r = 2^(1/6): three real modes.
    assert measured.n_modes == 3

    disabled = HtstOptions()
    disabled.enabled = False
    request_prefactor(disabled)
    gpridge.gp_minimize(oracle, x0, cfg, config)
    with pytest.raises(UnsupportedError):
        search_prefactor(HtstPoint.REACTANT)


def test_gp_neb_reports_three_halves_with_atoms_config():
    oracle = Counted(muller_brown_internal, MB_OFFSET)
    reactant = triatomic(MB_OFFSET, MB_MINIMUM)
    product = triatomic(MB_OFFSET, MB_PRODUCT)
    config = gpridge.GPNEBConfig()
    config.mode = gpridge.NEBMode.Standard
    config.verbose = False
    config.max_outer_iter = 300
    config.conv_tol = 0.05
    cfg = atoms_config(3)

    result = gpridge._core.gp_neb(
        oracle, reactant, product, 5, config, atoms_config=cfg
    )
    assert oracle.calls == result.oracle_calls
    for point, kind in (
        (HtstPoint.REACTANT, HtstKind.MINIMUM),
        (HtstPoint.TRANSITION, HtstKind.SADDLE),
        (HtstPoint.PRODUCT, HtstKind.MINIMUM),
    ):
        half = search_prefactor(point)
        assert half.kind == kind
        assert half.source == HtstSource.SURROGATE
        assert half.oracle_calls == 0

    options = HtstOptions()
    options.mode = HtstMode.MEASURED
    request_prefactor(options)
    oracle.calls = 0
    again = gpridge._core.gp_neb(oracle, reactant, product, 5, config, atoms_config=cfg)
    halves = [search_prefactor(p) for p in HtstPoint]
    assert again.oracle_calls == result.oracle_calls
    assert [h.oracle_calls for h in halves] == [18, 18, 18]
    assert oracle.calls == again.oracle_calls + 54
    assert halves[0].status == HtstStatus.OK
    assert halves[2].status == HtstStatus.OK

    gpridge._core.gp_neb(oracle, reactant, product, 5, config)
    with pytest.raises(UnsupportedError, match="atoms_config"):
        search_prefactor(HtstPoint.REACTANT)


def test_nonfinite_condition_fixed_options_do_not_extend_training():
    oracle = Counted(eckart_internal, ECKART_OFFSET)
    points = grid(ECKART_OFFSET, np.zeros(3), 0.06)
    gp, obs = fit(oracle, points, hssvd=False)
    n_before = obs.R.shape[0]
    snapshot = np.array(obs.R, copy=True)
    x_new = triatomic(ECKART_OFFSET, np.array([0.04, 0.03, -0.02]))
    e_new, g_new = oracle(x_new)
    added = gpridge.Observation()
    added.R = x_new[None, :]
    added.E = np.array([[e_new]])
    added.G = g_new[None, :]
    queries = x_new[None, :]
    options = DerivativeOptions()
    options.max_energy_std = math.nan
    with pytest.raises(InvalidArgumentError, match="non-finite"):
        gp.condition_fixed(obs, added, queries, options)
    assert obs.R.shape[0] == n_before
    np.testing.assert_array_equal(obs.R, snapshot)


def test_result_prefactor_outlives_the_next_search():
    oracle = Counted(muller_brown_internal, MB_OFFSET)
    reactant = triatomic(MB_OFFSET, MB_MINIMUM)
    product = triatomic(MB_OFFSET, MB_PRODUCT)
    config = gpridge.GPNEBConfig()
    config.mode = gpridge.NEBMode.Standard
    config.verbose = False
    config.max_outer_iter = 2
    config.conv_tol = 0.05
    cfg = atoms_config(3)
    first = gpridge._core.gp_neb(oracle, reactant, product, 3, config, atoms_config=cfg)
    half = first.prefactor(HtstPoint.REACTANT)
    saved = np.array(half.frequencies, copy=True)
    disabled = HtstOptions()
    disabled.enabled = False
    request_prefactor(disabled)
    gpridge._core.gp_neb(oracle, reactant, product, 3, config, atoms_config=cfg)
    with pytest.raises(UnsupportedError):
        search_prefactor(HtstPoint.REACTANT)
    again = first.prefactor(HtstPoint.REACTANT)
    np.testing.assert_array_equal(again.frequencies, saved)
    assert again.ln_sum == half.ln_sum
    assert again.n_modes == half.n_modes
    request_prefactor()


def test_htst_half_rejects_wrong_dimension_and_validates_request_masses():
    oracle = Counted(muller_brown_internal, MB_OFFSET)
    x_min = triatomic(MB_OFFSET, MB_MINIMUM)
    gp, _ = fit(oracle, grid(MB_OFFSET, MB_MINIMUM, 0.06))
    surr = HtstOptions()
    surr.mode = HtstMode.SURROGATE
    with pytest.raises(InvalidArgumentError, match="coordinate count"):
        htst_half(np.zeros(6), HtstKind.MINIMUM, model=gp, options=surr)

    cfg = atoms_config(3)
    min_cfg = gpridge.MinimizationConfig()
    min_cfg.verbose = False
    min_cfg.max_iter = 20
    request_prefactor(masses=np.array([1.0, 2.0]))
    with pytest.raises(InvalidArgumentError, match="one positive mass per atom"):
        gpridge.gp_minimize(oracle, x_min, cfg, min_cfg)
    # Subsequent search succeeds without the mismatched mass request leaking.
    res = gpridge.gp_minimize(oracle, x_min, cfg, min_cfg)
    assert math.isfinite(res.e_final)
    request_prefactor()


def test_diagonal_ln_sum_std_matches_mode_variances_and_blocks_early_stop(
    eckart_model,
):
    gp, _, _ = eckart_model
    x = triatomic(ECKART_OFFSET, np.array([0.02, 0.02, 0.02]))
    surr = HtstOptions()
    surr.mode = HtstMode.SURROGATE
    half = htst_half(x, HtstKind.SADDLE, model=gp, options=surr)
    assert half.status == HtstStatus.OK

    proj_opts = DerivativeOptions()
    proj_opts.project_rigid = True
    h_proj, _, report = gp.mean_hessian_batch(x[None, :], proj_opts)
    assert report.ok()
    evals, evecs = np.linalg.eigh(0.5 * (h_proj[0] + h_proj[0].T))
    w_sum = np.zeros((9, 9))
    max_mode_std = 0.0
    diagonal_total_var = 0.0
    for idx, lam in enumerate(evals):
        if lam <= 1e-8:
            continue
        v = evecs[:, idx]
        w_i = (0.5 / lam) * np.outer(v, v)
        var_i, r_i = gp.hessian_trace_variance(x[None, :], w_i[None, :, :])
        assert r_i.ok()
        diagonal_total_var += float(var_i[0])
        max_mode_std = max(max_mode_std, math.sqrt(max(float(var_i[0]), 0.0)))
        w_sum += w_i

    total_var, r_tot = gp.hessian_trace_variance(x[None, :], w_sum[None, :, :])
    assert r_tot.ok()
    # The diagonal sum defines ln_sum_std. The full trace must differ from
    # it by more than 1e-8 of the larger magnitude, the same gap the C test
    # requires. A bare != would also pass a one-ulp difference.
    full_trace = float(total_var[0])
    variance_scale = max(abs(full_trace), abs(diagonal_total_var))
    assert abs(full_trace - diagonal_total_var) > 1e-8 * variance_scale
    expected_std = math.sqrt(max(diagonal_total_var, 0.0))
    assert half.ln_sum_std == pytest.approx(expected_std, rel=1e-9, abs=1e-12)
    assert half.ln_sum_std > max_mode_std * 1.1

    mid = HtstOptions()
    mid.mode = HtstMode.SURROGATE
    mid.tolerance = 0.5 * (max_mode_std + half.ln_sum_std)
    mid_half = htst_half(x, HtstKind.SADDLE, model=gp, options=mid)
    assert not mid_half.converged


def test_soft_positive_mode_and_absolute_hz_units():
    no_proj = HtstOptions()
    no_proj.project_translation = False
    no_proj.project_rotation = False
    x1 = np.zeros(3)

    soft = htst_half_from_hessian(
        np.diag([1e-9, 1.0, 1.0]), x1, HtstKind.MINIMUM, options=no_proj
    )
    assert soft.status == HtstStatus.OK
    assert soft.n_modes == 3
    assert soft.n_negative == 0

    zero_mode = htst_half_from_hessian(
        np.diag([0.0, 1.0, 1.0]), x1, HtstKind.MINIMUM, options=no_proj
    )
    assert zero_mode.status == HtstStatus.WRONG_INDEX
    assert zero_mode.n_modes == 2

    k, m1, m2 = 3.0, 1.0, 4.0
    mu = m1 * m2 / (m1 + m2)
    h2 = np.zeros((6, 6))
    h2[0, 0] = h2[3, 3] = k
    h2[0, 3] = h2[3, 0] = -k
    x2 = np.array([0.0, 0.0, 0.0, 1.5, 0.0, 0.0])
    si = HtstOptions()
    si.omega_scale = gpridge.HTST_OMEGA_EV_ANGSTROM_AMU
    diatomic = htst_half_from_hessian(
        h2, x2, HtstKind.MINIMUM, options=si, masses=np.array([m1, m2])
    )
    expected_hz = math.sqrt(k / mu) * gpridge.HTST_OMEGA_EV_ANGSTROM_AMU / TWO_PI
    assert diatomic.status == HtstStatus.OK
    assert diatomic.n_modes == 1
    assert diatomic.frequencies[0] == pytest.approx(expected_hz, rel=1e-11)
    assert math.exp(diatomic.ln_sum) == pytest.approx(expected_hz, rel=1e-11)


def test_search_result_preserved_when_post_search_prefactor_raises():
    # 1. gp_minimize preserves x_final when post-search MEASURED oracle raises.
    base_min = Counted(muller_brown_internal, MB_OFFSET)
    x_min = triatomic(MB_OFFSET, MB_MINIMUM)
    cfg = atoms_config(3)
    min_cfg = gpridge.MinimizationConfig()
    min_cfg.verbose = False
    min_cfg.max_iter = 20
    min_cfg.max_oracle_calls = 3

    calls = [0]

    def failing_min_oracle(x):
        calls[0] += 1
        if calls[0] > 3:
            raise RuntimeError("post-search min boom")
        return base_min(x)

    measured = HtstOptions()
    measured.mode = HtstMode.MEASURED
    request_prefactor(measured)
    try:
        min_res = gpridge.gp_minimize(failing_min_oracle, x_min, cfg, min_cfg)
        assert min_res.oracle_calls <= 3
        assert np.all(np.isfinite(min_res.x_final))
        min_half = search_prefactor(HtstPoint.REACTANT)
        assert min_half.status == HtstStatus.UNAVAILABLE
        assert "post-search min boom" in min_half.message
    finally:
        request_prefactor()

    # 2. gp_neb preserves its band result when post-search MEASURED oracle raises.
    base_neb = Counted(muller_brown_internal, MB_OFFSET)
    reactant = triatomic(MB_OFFSET, MB_MINIMUM)
    product = triatomic(MB_OFFSET, MB_PRODUCT)
    neb_cfg = gpridge.GPNEBConfig()
    neb_cfg.mode = gpridge.NEBMode.Standard
    neb_cfg.verbose = False
    neb_cfg.max_outer_iter = 1
    neb_cfg.conv_tol = 1e6

    disabled = HtstOptions()
    disabled.enabled = False
    request_prefactor(disabled)
    dry = gpridge._core.gp_neb(
        base_neb, reactant, product, 3, neb_cfg, atoms_config=cfg
    )
    neb_budget = dry.oracle_calls

    neb_calls = [0]

    def failing_neb_oracle(x):
        neb_calls[0] += 1
        if neb_calls[0] > neb_budget:
            raise RuntimeError("post-search neb boom")
        return base_neb(x)

    request_prefactor(measured)
    try:
        neb_res = gpridge._core.gp_neb(
            failing_neb_oracle, reactant, product, 3, neb_cfg, atoms_config=cfg
        )
        assert neb_res.path is not None
        assert neb_res.oracle_calls == neb_budget
        neb_half = neb_res.prefactor(HtstPoint.REACTANT)
        assert neb_half.status == HtstStatus.UNAVAILABLE
        assert "post-search neb boom" in neb_half.message
        pref_half = search_prefactor(HtstPoint.REACTANT)
        assert pref_half.status == HtstStatus.UNAVAILABLE
        assert "post-search neb boom" in pref_half.message
    finally:
        request_prefactor()


def test_measured_with_periodic_model_matches_refined_projection():
    """MEASURED with a periodic (MIC) model drops rotation projection like REFINED."""
    x0 = np.array([0.0, 0.0, 0.0, 1.5, 0.1, 0.0, 0.1, 1.4, 0.2], dtype=float)

    def bowl(x):
        v = np.asarray(x, dtype=float)
        return 0.5 * float(v @ v), v.copy()

    points = [x0]
    for i in range(1, 5):
        pt = x0 + 0.05 * np.sin(1.0 + 0.7 * i * np.arange(1, 10))
        points.append(pt)

    obs = gpridge.Observation()
    rows = [bowl(p) for p in points]
    obs.R = np.array(points)
    obs.E = np.array([[e] for e, _ in rows])
    obs.G = np.array([g for _, g in rows])

    params = gpridge.default_gpr_parameters()
    params["max_iter"] = 30
    params["report_level"] = 0
    params["cell_dimensions"] = np.diag([20.0, 20.0, 20.0]).ravel()
    params["cell_periodic"] = np.array([1, 1, 1], dtype=np.int32)
    cfg = atoms_config(3)

    gp = gpridge.GaussianProcessRegression()
    gp.initialize(params, cfg)
    gp.set_hssvd_backend(True)
    gp.set_hyperparameters(obs, cfg)
    gp.optimize(obs)

    measured_opts = HtstOptions()
    measured_opts.mode = HtstMode.MEASURED
    assert measured_opts.project_translation is True
    assert measured_opts.project_rotation is True

    refined = htst_half(x0, HtstKind.MINIMUM, model=gp, oracle=bowl)
    measured = htst_half(
        x0, HtstKind.MINIMUM, model=gp, oracle=bowl, options=measured_opts
    )
    assert refined.status == HtstStatus.OK
    assert measured.status == HtstStatus.OK
    assert refined.n_projected == 3
    assert measured.n_projected == 3
    assert refined.n_modes == 6
    assert measured.n_modes == 6
    assert measured.ln_sum == pytest.approx(refined.ln_sum, abs=1e-6)

    # Without a model, MEASURED keeps the caller's projection flags.
    isolated = htst_half(x0, HtstKind.MINIMUM, oracle=bowl, options=measured_opts)
    assert isolated.status == HtstStatus.OK
    assert isolated.n_projected == 6
    assert isolated.n_modes == 3
