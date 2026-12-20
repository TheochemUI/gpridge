# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Invariants of the Goswami chirped imaginary-time kernel.

Finite-difference derivatives, inverse round-trips, bounce reflection,
profile-likelihood length selection, Bayesian-quadrature moments, and the
closed limits of the two-moment Goswami factor.  No mocks.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

warnings.filterwarnings(
    "ignore",
    message=r"gpridge\.instanton is experimental",
    category=UserWarning,
)

from gpridge.instanton.chirped_kernel import (  # noqa: E402
    ChirpSchedule,
    ChirpedPathHessianGP,
    chirped_action_bayesian_quadrature,
    cov_e_hform,
    cov_f_hform,
    cov_hh_form,
    goswami_factor_two_moment,
)


def _core(omega_ref: float) -> float:
    return math.pi * math.sqrt(3.0) / omega_ref


def _central_dtau(schedule: ChirpSchedule, half_period: float, u: float) -> float:
    scale = max(1.0, abs(schedule.alpha))
    step = min(1e-6 / scale, 0.49 * u, 0.49 * (1.0 - u))
    plus = schedule.tau(u + step, half_period)
    minus = schedule.tau(u - step, half_period)
    return (plus - minus) / (2.0 * step)


def _physical_schedules():
    omega = 2.0
    return [
        ChirpSchedule.uniform(),
        ChirpSchedule(kind="barrier_sinh", alpha=0.0, u0=0.3),
        ChirpSchedule.barrier_sinh(2.5, 0.0),
        ChirpSchedule.barrier_sinh(3.0, 0.4),
        ChirpSchedule.barrier_sinh(8.0, 0.85),
        ChirpSchedule.barrier_sinh_matched(20.0, omega),
        ChirpSchedule.goswami(30.0, omega, 0.25, 0.05),
        ChirpSchedule.goswami(40.0, omega, 0.5, 0.25),
        ChirpSchedule.goswami_harmonic3(40.0, 1.5, 0.2, 0.05, -0.1),
    ]


def _assert_goswami_identities(
    out: dict, one_way_action: float, hbar: float = 1.0
) -> None:
    """log(1+e^sigma), g, and transmission are one stable identity."""
    sigma = out["sigma_eff"]
    log_one_plus = float(np.logaddexp(0.0, sigma))
    bounce = 2.0 * one_way_action / hbar
    assert out["log_g"] == pytest.approx(bounce - log_one_plus, abs=1e-9, rel=0.0)
    assert out["transmission"] == pytest.approx(
        math.exp(-log_one_plus), abs=1e-15, rel=1e-12
    )
    assert out["g"] == pytest.approx(math.exp(out["log_g"]), abs=1e-12, rel=1e-12)
    # g * exp(-S_bounce/hbar) is the transmission for every weight and every branch.
    assert out["g"] * math.exp(-bounce) == pytest.approx(
        out["transmission"], abs=1e-15, rel=1e-9
    )


def test_metric_derivative_matches_a_central_difference():
    half_period = 8.0
    for schedule in _physical_schedules():
        for u in np.linspace(1e-4, 1.0 - 1e-4, 17):
            analytic = schedule.dtau_du(float(u), half_period)
            numeric = _central_dtau(schedule, half_period, float(u))
            assert numeric == pytest.approx(analytic, rel=1e-7, abs=1e-8)
        assert schedule.dtau_du(0.3, half_period) > 0.0


def test_endpoints_are_exact_and_the_metric_stays_positive():
    half_period = 6.0
    for schedule in _physical_schedules():
        assert schedule.tau(0.0, half_period) == pytest.approx(0.0, abs=1e-12)
        assert schedule.tau(1.0, half_period) == pytest.approx(
            half_period, rel=0.0, abs=1e-12
        )
        slopes = [
            schedule.dtau_du(float(u), half_period) for u in np.linspace(0.0, 1.0, 11)
        ]
        assert min(slopes) > 0.0
        taus = [schedule.tau(float(u), half_period) for u in np.linspace(0.0, 1.0, 11)]
        assert all(right > left for left, right in zip(taus, taus[1:]))


def test_inverse_round_trip_and_out_of_range_clamps():
    half_period = 7.5
    for schedule in _physical_schedules():
        for u in np.linspace(0.0, 1.0, 21):
            tau = schedule.tau(float(u), half_period)
            recovered = schedule.invert_tau(tau, half_period)
            assert recovered == pytest.approx(u, abs=1e-12)
            assert schedule.tau(recovered, half_period) == pytest.approx(tau, abs=1e-10)
        assert schedule.invert_tau(-1.0, half_period) == 0.0
        assert schedule.invert_tau(0.0, half_period) == 0.0
        assert schedule.invert_tau(half_period, half_period) == 1.0
        assert schedule.invert_tau(half_period + 3.0, half_period) == 1.0


def test_hyperbolic_overflow_scaling_and_strong_chirp_wing_inversion():
    # Large alpha overflows unscaled sinh/cosh (> 700); scaled path stays finite and accurate.
    s704 = ChirpSchedule.barrier_sinh(704.0, 0.0)
    assert s704.tau(0.0, 1.0) == pytest.approx(0.0, abs=1e-15)
    assert s704.tau(1.0, 1.0) == pytest.approx(1.0, rel=1e-12)
    assert s704.dtau_du(1.0, 1.0) == pytest.approx(704.0, rel=1e-12)

    s800 = ChirpSchedule.barrier_sinh(800.0, 0.0)
    tau_800 = s800.tau(0.99, 1.0)
    dtau_800 = s800.dtau_du(0.99, 1.0)
    assert tau_800 == pytest.approx(math.exp(-8.0), rel=1e-12)
    assert dtau_800 == pytest.approx(800.0 * math.exp(-8.0), rel=1e-12)
    assert _central_dtau(s800, 1.0, 0.99) == pytest.approx(dtau_800, rel=1e-6)

    # Moderate alpha with huge half-period triggers log-overflow guard before scaling.
    s20 = ChirpSchedule.barrier_sinh(20.0, 0.0)
    assert s20.dtau_du(1.0, 1e300) == pytest.approx(
        20.0 * 1e300 / math.tanh(20.0), rel=1e-12
    )

    # Strong chirp wing inversion must use relative tau residual, not period residual.
    for alpha in (40.0, 50.0):
        sched = ChirpSchedule.barrier_sinh(alpha, 0.0)
        for u in (0.05, 0.25, 0.5, 0.85):
            tau = sched.tau(u, 1.0)
            assert sched.invert_tau(tau, 1.0) == pytest.approx(u, abs=1e-12)


def test_zero_alpha_chirp_is_the_uniform_map():
    half_period = 5.0
    chirp = ChirpSchedule(kind="barrier_sinh", alpha=0.0, u0=0.4)
    uniform = ChirpSchedule.uniform()
    for u in (0.0, 0.2, 0.7, 1.0):
        assert chirp.tau(u, half_period) == uniform.tau(u, half_period)
        assert chirp.dtau_du(u, half_period) == uniform.dtau_du(u, half_period)
    assert chirp.invert_tau(2.5, half_period) == pytest.approx(0.5)
    assert uniform.invert_tau(1.5, 4.0) == pytest.approx(1.5 / 4.0)
    assert uniform.tau(0.3, 4.0) == pytest.approx(1.2)
    assert uniform.dtau_du(0.8, 4.0) == pytest.approx(4.0)


def test_matched_core_speed_solves_the_sinh_transcendental():
    omega = 1.7
    half_period = 25.0
    core = _core(omega)
    barrier = ChirpSchedule.barrier_sinh_matched(half_period, omega)
    goswami = ChirpSchedule.goswami(half_period, omega, 0.22, -0.04)
    harmonic = ChirpSchedule.goswami_harmonic3(half_period, omega, 0.2, 0.05, -0.03)
    assert barrier.kind == "barrier_sinh"
    assert goswami.kind == "goswami_deformed_cosine"
    assert harmonic.kind == "goswami_deformed_cosine"
    assert barrier.u0 == 0.0 and goswami.u0 == 0.0 and harmonic.u0 == 0.0

    target = half_period / core
    assert math.sinh(barrier.alpha) / barrier.alpha == pytest.approx(target, rel=1e-12)
    assert barrier.dtau_du(0.0, half_period) == pytest.approx(core, rel=1e-12)

    theta_prime = 1.0 - 0.22 - (-0.04)
    goswami_target = target * theta_prime
    assert math.sinh(goswami.alpha) / goswami.alpha == pytest.approx(
        goswami_target, rel=1e-12
    )
    assert goswami.dtau_du(0.0, half_period) == pytest.approx(core, rel=1e-12)
    assert goswami.delta3 == 0.0

    theta_prime_3 = 1.0 - 0.2 - 0.05 - (-0.03)
    harmonic_target = target * theta_prime_3
    assert math.sinh(harmonic.alpha) / harmonic.alpha == pytest.approx(
        harmonic_target, rel=1e-12
    )
    assert harmonic.dtau_du(0.0, half_period) == pytest.approx(core, rel=1e-12)
    assert harmonic.delta3 == pytest.approx(-0.03)

    short, long = 10.0, 100.0
    alpha_short = ChirpSchedule.barrier_sinh_matched(short, omega).alpha
    alpha_long = ChirpSchedule.barrier_sinh_matched(long, omega).alpha
    assert 0.0 < alpha_short < alpha_long < 50.0


def test_short_periods_fall_back_to_the_uniform_schedule():
    omega = 2.0
    core = _core(omega)
    assert ChirpSchedule.barrier_sinh_matched(core, omega) == ChirpSchedule.uniform()
    assert ChirpSchedule.barrier_sinh_matched(core * 1.01, omega).kind == "barrier_sinh"
    assert ChirpSchedule.goswami(core, omega) == ChirpSchedule.uniform()
    assert ChirpSchedule.goswami(core * 2.0, omega).kind == "goswami_deformed_cosine"
    assert ChirpSchedule.goswami_harmonic3(core, omega) == ChirpSchedule.uniform()
    assert (
        ChirpSchedule.goswami_harmonic3(core * 3.0, omega).kind
        == "goswami_deformed_cosine"
    )


def test_goswami_aliases_are_the_same_schedule():
    args = (18.0, 1.3, 0.15, -0.05)
    direct = ChirpSchedule.goswami(*args)
    assert direct == ChirpSchedule.goswami_deformed_cosine(*args)
    assert direct == ChirpSchedule.goswami_warren(*args)
    assert direct.kind == "goswami_deformed_cosine"


@pytest.mark.parametrize(
    "args",
    [
        (0.0, 0.0),
        (-1.0, 0.0),
        (math.nan, 0.0),
        (math.inf, 0.0),
        (-math.inf, 0.2),
        (1.0, -1e-15),
        (1.0, 1.0),
        (1.0, 1.5),
    ],
)
def test_barrier_sinh_rejects_nonpositive_alpha_or_u0_outside_unit_interval(args):
    with pytest.raises(ValueError, match="barrier_sinh requires alpha > 0"):
        ChirpSchedule.barrier_sinh(*args)


@pytest.mark.parametrize(
    "args",
    [
        (0.0, 1.0),
        (-2.0, 1.0),
        (1.0, 0.0),
        (1.0, -3.0),
        (math.nan, 1.0),
        (1.0, math.nan),
    ],
)
def test_barrier_sinh_matched_requires_positive_period_and_frequency(args):
    with pytest.raises(ValueError, match="half_period and omega_ref must be positive"):
        ChirpSchedule.barrier_sinh_matched(*args)


@pytest.mark.parametrize(
    "args",
    [
        (0.0, 1.0, 0.1, 0.1),
        (-2.0, 1.0, 0.1, 0.1),
        (1.0, 0.0, 0.1, 0.1),
        (1.0, -1.0, 0.1, 0.1),
        (math.nan, 1.0, 0.1, 0.1),
        (5.0, math.nan, 0.1, 0.1),
        (5.0, 1.0, 0.9, 0.2),
        (5.0, 1.0, -0.9, -0.2),
        (5.0, 1.0, 0.96, 0.0),
    ],
)
def test_goswami_rejects_nonpositive_scales_and_large_deformations(args):
    with pytest.raises(ValueError, match="invalid goswami parameters"):
        ChirpSchedule.goswami(*args)


@pytest.mark.parametrize(
    "args",
    [
        (0.0, 1.0, 0.1, 0.1, 0.0),
        (1.0, 0.0, 0.1, 0.1, 0.0),
        (1.0, -2.0, 0.1, 0.1, 0.0),
        (-1.0, 1.0, 0.1, 0.1, 0.0),
        (math.nan, 1.0, 0.1, 0.0, 0.0),
        (5.0, 1.0, 0.5, 0.3, 0.2),
        (5.0, 1.0, -0.4, -0.4, -0.2),
    ],
)
def test_harmonic3_rejects_invalid_parameters(args):
    with pytest.raises(ValueError, match="invalid goswami_harmonic3 parameters"):
        ChirpSchedule.goswami_harmonic3(*args)


def test_warped_angle_is_pi_periodic_and_bounce_symmetric():
    half_period = 3.0
    beta = 2.0 * half_period
    model = ChirpedPathHessianGP(
        ChirpSchedule.barrier_sinh(2.0, 0.25), half_period, d=1
    )
    uniform = ChirpedPathHessianGP(ChirpSchedule.uniform(), half_period, d=1)
    assert uniform.warped_angle_from_tau(0.0) == 0.0
    assert uniform.warped_angle_from_tau(half_period) == pytest.approx(math.pi)
    assert uniform.warped_angle_from_tau(0.5) == pytest.approx(
        math.pi * 0.5 / half_period
    )
    for tau in np.linspace(-1.5, 4.0 * beta, 23):
        phi = model.warped_angle_from_tau(float(tau))
        assert 0.0 <= phi <= math.pi
        assert phi == pytest.approx(model.warped_angle_from_tau(beta - float(tau)))
        assert phi == pytest.approx(model.warped_angle_from_tau(float(tau) + beta))
        assert phi == pytest.approx(model.warped_angle_from_tau(-float(tau)))
        folded = float(tau) % beta
        folded = beta - folded if folded > half_period else folded
        assert phi == pytest.approx(
            math.pi * model.schedule.invert_tau(folded, half_period)
        )


def test_training_hessians_interpolate_and_share_the_reflected_orbit():
    half_period = 20.0
    schedule = ChirpSchedule.goswami(half_period, 2.0, 0.25, 0.05)
    assert schedule.kind == "goswami_deformed_cosine"
    beta = 2.0 * half_period
    taus = np.array([1.0, 4.0, 9.0, 15.0])
    model = ChirpedPathHessianGP(schedule, half_period, d=2, jitter=1e-12)
    hessians = []
    for tau in taus:
        cosine = math.cos(model.warped_angle_from_tau(float(tau)))
        hessians.append(
            np.array(
                [
                    [2.0 + 0.3 * cosine, 0.1 * cosine],
                    [0.1 * cosine, 1.5 - 0.2 * cosine],
                ],
                dtype=np.float64,
            )
        )
    hessians = np.stack(hessians)
    assert model.n_samples == 0
    assert model.add_tau(taus.tolist(), hessians) == 4
    assert model.n_samples == 4
    # Bounce images are the same warped angle, so they must not be stored twice.
    reflected = np.array([9.0, -1.0, beta - 4.0])
    assert model.add_tau(reflected, np.ones((3, 2, 2))) == 0
    assert model.n_samples == 4

    length = model.fit()
    assert length > 0.0
    mean, std = model.predict_tau(taus)
    reflected_mean, reflected_std = model.predict_tau(beta - taus)
    periodic_mean, _ = model.predict_tau(taus + 3.0 * beta)
    negative_mean, _ = model.predict_tau(-taus)
    assert mean.shape == (4, 2, 2)
    assert std.shape == (4,)
    np.testing.assert_allclose(mean, hessians, atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(reflected_mean, mean, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(reflected_std, std, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(periodic_mean, mean, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(negative_mean, mean, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(mean, np.swapaxes(mean, -1, -2), atol=1e-12, rtol=0.0)
    assert np.max(std) < 1e-4


def test_marginal_likelihood_prefers_a_long_kernel_for_flat_hessians():
    grid = np.geomspace(0.05, 1.5, 8)
    abscissa = np.linspace(0.15, math.pi - 0.15, 7)

    def fitted_length(values: np.ndarray) -> float:
        model = ChirpedPathHessianGP(ChirpSchedule.uniform(), math.pi, d=1)
        model.add_tau(abscissa, np.asarray(values, dtype=np.float64).reshape(-1, 1, 1))
        length = model.fit()
        assert any(
            math.isclose(length, float(node), rel_tol=0.0, abs_tol=1e-15)
            for node in grid
        )
        return length

    flat = fitted_length(np.ones(abscissa.size))
    oscillatory = fitted_length(np.cos(6.0 * abscissa))
    assert oscillatory < flat


def test_profile_likelihood_is_invariant_to_rescaling_each_hessian():
    half_period = 4.0
    taus = np.array([0.3, 1.1, 2.4])
    base = []
    model = ChirpedPathHessianGP(
        ChirpSchedule.uniform(), half_period, d=2, jitter=1e-12
    )
    for tau in taus:
        cosine = math.cos(math.pi * float(tau) / half_period)
        base.append(np.array([[1.0 + cosine, 0.2], [0.2, -0.5 * cosine]]))
    base = np.stack(base)
    assert model.add_tau(taus, base) == 3
    length = model.fit()
    mean, _ = model.predict_tau(taus)

    scaled = ChirpedPathHessianGP(
        ChirpSchedule.uniform(), half_period, d=2, jitter=1e-12
    )
    scaled.add_tau(taus, -2.5 * base)
    assert scaled.fit() == pytest.approx(length)
    scaled_mean, _ = scaled.predict_tau(list(taus))
    np.testing.assert_allclose(scaled_mean, -2.5 * mean, atol=1e-8, rtol=0.0)


def test_one_sample_forces_length_one_half_and_pins_the_orbit():
    model = ChirpedPathHessianGP(
        ChirpSchedule.uniform(), half_period=2.0, d=2, length=0.2
    )
    sample = np.array([[[4.0, 0.0], [0.0, -1.0]]])
    # One stored angle: the reflected copy is dropped inside the same call.
    assert model.add_tau([0.3, 4.0 - 0.3], np.vstack([sample, sample * 3.0])) == 1
    assert model.n_samples == 1
    assert model.fit(grid=np.array([0.2, 0.9])) == pytest.approx(0.5)
    mean, std = model.predict_tau([0.3, -0.3, 4.0 - 0.3, 1.0])
    np.testing.assert_allclose(mean[:3, 0, 0], 4.0, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(mean[:3, 1, 1], -1.0, atol=1e-6, rtol=0.0)
    assert np.max(std[:3]) < 1e-3
    assert std[3] > 1.0
    # A second prediction uses the factorisation already built by fit.
    again, _ = model.predict_tau([0.3])
    np.testing.assert_allclose(again, mean[:1], atol=0.0, rtol=0.0)


def test_duplicate_sample_keeps_the_first_hessian_and_a_new_one_is_learned():
    model = ChirpedPathHessianGP(ChirpSchedule.uniform(), 1.0, d=1, jitter=1e-12)
    assert model.add_tau([0.2, 0.2, 0.55], [[[1.0]], [[8.0]], [[2.0]]]) == 2
    assert model.n_samples == 2
    model.fit(grid=np.array([0.35]))
    assert model.add_tau([0.2], [[[5.0]]]) == 0
    held, _ = model.predict_tau([0.2])
    assert held[0, 0, 0] == pytest.approx(1.0, abs=1e-6)
    assert model.add_tau([0.9], [[[4.0]]]) == 1
    updated, updated_std = model.predict_tau([0.9])
    assert updated[0, 0, 0] == pytest.approx(4.0, abs=1e-5)
    assert updated_std[0] < 1e-3


def test_zero_hessians_have_a_zero_posterior_and_implicit_fit_runs():
    model = ChirpedPathHessianGP(ChirpSchedule.uniform(), 1.0, d=2)
    model.add_tau([0.2, 0.7], np.zeros((2, 2, 2)))
    assert model._alpha is None
    mean, std = model.predict_tau([0.2, 0.45, 0.7])
    assert model.length > 0.0
    assert np.max(np.abs(mean)) == 0.0
    assert np.all(std == 0.0)


def test_indefinite_length_scales_are_skipped_by_the_cholesky_search():
    model = ChirpedPathHessianGP(ChirpSchedule.uniform(), 1.0, d=1, jitter=-0.5)
    assert model.add_tau([0.0, 1.0], [[[1.0]], [[-1.0]]]) == 2
    # The long scale makes the squared-exponential matrix indefinite at this jitter.
    length = model.fit(grid=np.array([10.0, 1e-3]))
    assert length == pytest.approx(1e-3)
    mean, std = model.predict_tau([0.0, 0.5])
    assert np.all(np.isfinite(mean))
    assert np.all(np.isfinite(std))


def test_fit_and_predict_require_at_least_one_sample():
    model = ChirpedPathHessianGP(ChirpSchedule.uniform(), 1.0, d=1)
    with pytest.raises(RuntimeError, match="no samples"):
        model.fit()
    with pytest.raises(RuntimeError, match="no samples"):
        model.predict_tau([0.2])


def test_bayesian_quadrature_matches_the_integral_and_the_quadratic_form():
    nodes = np.array([0.0, 0.5, 1.0])
    weights = np.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
    metric = 1.0 + nodes + 0.5 * nodes**2
    energy = 2.0 - nodes
    # (1/2 u^2 + u + 1)(2 - u) is degree 3, so 3-point Lobatto integrates it.
    product = np.polymul(np.array([0.5, 1.0, 1.0]), np.array([-1.0, 2.0]))
    antiderivative = np.polyint(product)
    exact = float(np.polyval(antiderivative, 1.0) - np.polyval(antiderivative, 0.0))
    factor = np.array([[0.4, 0.1], [0.0, 0.3], [-0.2, 0.2]])
    covariance = factor @ factor.T
    weighted = weights * metric

    posterior = chirped_action_bayesian_quadrature(
        covariance, energy.reshape(-1, 1), weights.reshape(1, -1), metric
    )
    expected_variance = float(weighted @ covariance @ weighted)
    expected_acquisition = (weighted**2) * np.diag(covariance)
    assert posterior["potential_half_action_mean"] == pytest.approx(exact, rel=1e-12)
    assert posterior["potential_half_action_mean"] == pytest.approx(
        float(weighted @ energy)
    )
    assert posterior["potential_half_action_variance"] == pytest.approx(
        expected_variance
    )
    assert posterior["potential_half_action_std"] == pytest.approx(
        math.sqrt(expected_variance)
    )
    np.testing.assert_allclose(posterior["node_energy_variance"], np.diag(covariance))
    np.testing.assert_allclose(
        posterior["node_acquisition_score"], expected_acquisition
    )
    assert posterior["most_uncertain_node"] == int(np.argmax(expected_acquisition))
    assert type(posterior["most_uncertain_node"]) is int

    # Linearity of the posterior mean in the nodal energies.
    other = np.array([0.5, -1.0, 2.0])
    summed = chirped_action_bayesian_quadrature(
        covariance, energy + 3.0 * other, weights, metric
    )
    first = chirped_action_bayesian_quadrature(covariance, energy, weights, metric)
    second = chirped_action_bayesian_quadrature(covariance, other, weights, metric)
    assert summed["potential_half_action_mean"] == pytest.approx(
        first["potential_half_action_mean"] + 3.0 * second["potential_half_action_mean"]
    )


def test_bayesian_quadrature_clips_negative_variance_and_ranks_the_positive_node():
    weights = np.ones(3)
    metric = np.ones(3)
    energy = np.array([0.2, -0.4, 0.8])
    covariance = np.diag([-2.0, 0.1, -2.0])
    posterior = chirped_action_bayesian_quadrature(covariance, energy, weights, metric)
    assert posterior["potential_half_action_variance"] == 0.0
    assert posterior["potential_half_action_std"] == 0.0
    np.testing.assert_allclose(posterior["node_energy_variance"], [0.0, 0.1, 0.0])
    np.testing.assert_allclose(
        posterior["node_acquisition_score"], [0.0, 0.1, 0.0], atol=1e-15
    )
    assert posterior["most_uncertain_node"] == 1
    assert posterior["potential_half_action_mean"] == pytest.approx(
        float(np.sum(energy))
    )


def test_reexported_covariances_match_the_zero_separation_contraction():
    delta = np.zeros(3)
    direction_p = np.array([0.2, -0.4, 0.5])
    direction_q = np.array([1.0, 0.3, -0.7])
    assert cov_e_hform(delta, direction_p, direction_q) == pytest.approx(
        -float(direction_p @ direction_q)
    )
    left_u = np.array([1.0, 0.0, 0.0])
    left_v = np.array([0.0, 1.0, 0.0])
    contraction = (
        float(left_u @ left_v) * float(direction_p @ direction_q)
        + float(left_u @ direction_p) * float(left_v @ direction_q)
        + float(left_v @ direction_p) * float(left_u @ direction_q)
    )
    assert cov_hh_form(
        delta, left_u, left_v, direction_p, direction_q
    ) == pytest.approx(contraction)
    # A force/Hessian block vanishes with the separation when the force direction is orthogonal.
    assert cov_f_hform(delta, left_u, direction_p, direction_q) == pytest.approx(0.0)
    shift = np.array([0.3, -0.1, 0.2])
    assert cov_f_hform(shift, left_u, direction_p, direction_q) != 0.0


def test_one_moment_factor_obeys_the_wkb_fermi_limit():
    def transmission(action: float) -> float:
        out = goswami_factor_two_moment(
            energy=0.3,
            barrier_energy=1.0,
            reactant_energy=0.0,
            one_way_action=action,
            half_period=1.0,
        )
        assert math.isnan(out["eta2_shape"])
        assert out["eckart_null_residual"] == 0.0
        assert out["anharmonic_weight"] == 0.0
        assert out["delta_sigma_dunham"] == 0.0
        assert out["sigma_eff"] == pytest.approx(2.0 * action)
        _assert_goswami_identities(out, action)
        return out["transmission"]

    # sigma = 40 is the last value that still takes log1p(exp(sigma));
    # sigma = 42 and sigma = 800 do not.
    # exp(800) would overflow, so the large-action value locks the stable branch.
    at_boundary = goswami_factor_two_moment(0.5, 1.0, 0.0, 20.0, 1.0)
    above = goswami_factor_two_moment(0.5, 1.0, 0.0, 21.0, 1.0)
    deep = goswami_factor_two_moment(0.5, 1.0, 0.0, 400.0, 1.0)
    assert at_boundary["sigma_eff"] == pytest.approx(40.0)
    assert above["sigma_eff"] == pytest.approx(42.0)
    assert deep["sigma_eff"] == pytest.approx(800.0)
    assert deep["sigma_eff"] > 40.0
    _assert_goswami_identities(at_boundary, 20.0)
    _assert_goswami_identities(above, 21.0)
    _assert_goswami_identities(deep, 400.0)
    assert deep["transmission"] == 0.0
    assert deep["g"] == pytest.approx(1.0, abs=1e-12)
    assert transmission(30.0) < transmission(25.0) < transmission(21.0)
    assert above["anharmonic_weight"] == 0.0


def test_anharmonic_weight_turns_off_for_a_thin_barrier_or_the_barrier_top():
    # alpha_E = 2 * delta_E_react * (beta / 2) / hbar = 2e-14, below the 1e-12 Dunham threshold.
    thin = goswami_factor_two_moment(
        energy=1e-4,
        barrier_energy=1.0,
        reactant_energy=0.0,
        one_way_action=1e-3,
        half_period=1e-10,
    )
    assert thin["anharmonic_weight"] == 0.0
    assert thin["delta_sigma_dunham"] == 0.0
    assert thin["sigma_eff"] == pytest.approx(2e-3)
    _assert_goswami_identities(thin, 1e-3)

    # Shape weight is already zero while alpha_E is O(1), so the correction stays off.
    stiff = goswami_factor_two_moment(0.3, 1.0, 0.0, 10.0, 1.0)
    assert stiff["anharmonic_weight"] == 0.0
    assert stiff["delta_sigma_dunham"] == 0.0
    assert stiff["sigma_eff"] == pytest.approx(20.0)
    assert stiff["sigma_eff"] <= 40.0

    near_top = goswami_factor_two_moment(1.0 - 1e-12, 1.0, 0.0, 0.3, 1.5)
    assert math.isnan(near_top["eta2_shape"])
    assert near_top["anharmonic_weight"] == 0.0
    assert near_top["delta_sigma_dunham"] == 0.0


def test_two_moment_weight_saturates_and_activates_the_dunham_shift():
    kwargs = dict(
        energy=0.4,
        barrier_energy=1.0,
        reactant_energy=0.0,
        one_way_action=0.2,
        half_period=2.0,
    )
    missing = goswami_factor_two_moment(**kwargs)
    negative = goswami_factor_two_moment(**kwargs, moment_i3=-1.0)
    eckart = goswami_factor_two_moment(**kwargs, moment_i3=0.13)
    strong = goswami_factor_two_moment(**kwargs, moment_i3=5.0)
    assert math.isnan(missing["eta2_shape"])
    assert missing["eckart_null_residual"] == 0.0
    assert 0.0 <= missing["anharmonic_weight"] <= 1.0
    assert negative["anharmonic_weight"] == 0.0
    assert negative["delta_sigma_dunham"] == 0.0
    assert 0.0 < eckart["anharmonic_weight"] < 4.0
    assert eckart["eckart_null_residual"] == pytest.approx(0.0, abs=1e-12)
    assert eckart["delta_sigma_dunham"] != 0.0
    assert strong["anharmonic_weight"] == 4.0
    assert strong["eckart_null_residual"] != 0.0
    assert math.isfinite(eckart["eta2_shape"])
    for branch, action in (
        (missing, 0.2),
        (negative, 0.2),
        (eckart, 0.2),
        (strong, 0.2),
    ):
        _assert_goswami_identities(branch, action)
    assert missing["anharmonic_weight"] != eckart["anharmonic_weight"]

    # z0 is numerically zero next to the barrier top, so the two-moment weight is off.
    atop = goswami_factor_two_moment(1.0 - 1e-15, 1.0, 0.0, 0.2, 2.0, moment_i3=0.1)
    assert atop["anharmonic_weight"] == 0.0
    assert atop["delta_sigma_dunham"] == 0.0
    assert math.isfinite(atop["eta2_shape"])

    # Positive weight and sigma > 40 together: the Dunham shift uses the stable log branch.
    shifted = goswami_factor_two_moment(0.5, 1.0, 0.0, 21.0, 100.0)
    assert shifted["anharmonic_weight"] > 0.0
    assert shifted["delta_sigma_dunham"] != 0.0
    assert shifted["sigma_eff"] > 40.0
    _assert_goswami_identities(shifted, 21.0)

    # Same energies with a moderate period stay at sigma <= 40 while the weight is still on.
    moderate = goswami_factor_two_moment(0.5, 1.0, 0.0, 4.0, 10.0)
    assert moderate["anharmonic_weight"] > 0.0
    assert moderate["delta_sigma_dunham"] != 0.0
    assert moderate["sigma_eff"] <= 40.0
    _assert_goswami_identities(moderate, 4.0)


def test_negative_half_period_disables_the_dunham_logarithm():
    # alpha_E changes sign with the period, so 1 - exp(-2 alpha_E) is not a positive log argument.
    out = goswami_factor_two_moment(
        energy=0.4,
        barrier_energy=1.0,
        reactant_energy=0.0,
        one_way_action=0.2,
        half_period=-1.0,
    )
    assert out["delta_sigma_dunham"] == 0.0
    assert out["sigma_eff"] == pytest.approx(0.4)
    assert math.isfinite(out["log_g"])
    _assert_goswami_identities(out, 0.2)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(
            energy=1.0,
            barrier_energy=1.0,
            reactant_energy=0.0,
            one_way_action=0.2,
            half_period=1.0,
        ),
        dict(
            energy=1.2,
            barrier_energy=1.0,
            reactant_energy=0.0,
            one_way_action=0.2,
            half_period=1.0,
        ),
        dict(
            energy=0.0,
            barrier_energy=1.0,
            reactant_energy=0.0,
            one_way_action=0.2,
            half_period=1.0,
        ),
        dict(
            energy=-0.2,
            barrier_energy=1.0,
            reactant_energy=0.0,
            one_way_action=0.2,
            half_period=1.0,
        ),
        dict(
            energy=0.2,
            barrier_energy=0.2,
            reactant_energy=0.2,
            one_way_action=0.2,
            half_period=1.0,
        ),
        dict(
            energy=0.2,
            barrier_energy=0.3,
            reactant_energy=0.5,
            one_way_action=0.2,
            half_period=1.0,
        ),
        dict(
            energy=0.2,
            barrier_energy=1.0,
            reactant_energy=0.0,
            one_way_action=0.2,
            half_period=1.0,
            hbar=0.0,
        ),
        dict(
            energy=0.2,
            barrier_energy=1.0,
            reactant_energy=0.0,
            one_way_action=0.2,
            half_period=1.0,
            hbar=-0.5,
        ),
        dict(
            energy=math.nan,
            barrier_energy=1.0,
            reactant_energy=0.0,
            one_way_action=0.2,
            half_period=1.0,
        ),
        dict(
            energy=0.2,
            barrier_energy=math.nan,
            reactant_energy=0.0,
            one_way_action=0.2,
            half_period=1.0,
        ),
        dict(
            energy=0.2,
            barrier_energy=1.0,
            reactant_energy=0.0,
            one_way_action=0.2,
            half_period=1.0,
            hbar=math.nan,
        ),
    ],
)
def test_goswami_factor_rejects_energies_that_are_not_strictly_inside_the_barrier(
    kwargs,
):
    with pytest.raises(ValueError, match="invalid energies or hbar"):
        goswami_factor_two_moment(**kwargs)
