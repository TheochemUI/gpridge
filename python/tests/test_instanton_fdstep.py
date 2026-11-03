"""Finite-difference Hessians, the ECnoise estimate and the five-point step."""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [
    os.path.join(HERE, ".."),
    os.path.join(HERE, "..", "gpr_optim", "instanton", "spectral"),
]

from gpr_optim.instanton import fdstep  # noqa: E402


def _sextic(a):
    """V = sum_i a_i x_i^6 + x_0 x_1. g_i^(5) along e_i is 720 a_i."""

    def raw(x, deriv):
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        e = np.sum(a * x**6, axis=1) + x[:, 0] * x[:, 1]
        g = 6.0 * a * x**5
        g[:, 0] += x[:, 1]
        g[:, 1] += x[:, 0]
        return e, g, None

    def hess(x):
        h = np.diag(30.0 * a * x**4)
        h[0, 1] = h[1, 0] = 1.0
        return h

    return raw, hess


def _quartic():
    """V = sum_i x_i^4 / 4. Its gradient is cubic, so the 5-point stencil is exact."""

    def raw(x, deriv):
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        return np.sum(x**4, axis=1) / 4.0, x**3, None

    return raw


def test_five_point_exact_on_cubic_gradient():
    raw = _quartic()
    x = np.array([[0.3, -0.7, 1.1]])
    h5 = fdstep.hessians(raw, x, 1e-2, 5)[0]
    assert np.max(np.abs(h5 - np.diag(3.0 * x[0] ** 2))) < 1e-12


def test_three_point_error_is_second_order():
    raw = _quartic()
    x = np.array([[0.3, -0.7, 1.1]])
    exact = np.diag(3.0 * x[0] ** 2)
    e1 = np.max(np.abs(fdstep.hessians(raw, x, 2e-2, 3)[0] - exact))
    e2 = np.max(np.abs(fdstep.hessians(raw, x, 1e-2, 3)[0] - exact))
    assert abs(np.log2(e1 / e2) - 2.0) < 1e-3


def test_fifth_derivative_reads_the_sextic():
    a = np.array([0.5, 1.5, 2.0])
    raw, _ = _sextic(a)
    g5, rows = fdstep.fifth_derivative(raw, np.array([[0.2, -0.4, 0.6]]), 0.2)
    # The smallest clean steps carry roundoff, and h* takes G5 to the power 1/5.
    assert abs(g5 - 720.0 * 2.0) / (720.0 * 2.0) < 1e-3
    row = rows[0]
    assert all(round(row["orders"][j]) == 4 for j in row["clean"])
    assert round(row["orders"][-1]) != 4


def test_fifth_derivative_refuses_an_exact_stencil():
    with pytest.raises(RuntimeError):
        fdstep.fifth_derivative(_quartic(), np.array([[0.3, -0.7, 1.1]]), 0.1)


def test_ecnoise_recovers_uniform_noise():
    rng = np.random.default_rng(7)
    level = 1e-9
    t = np.linspace(-4e-3, 4e-3, 9)
    smooth = np.sin(t)[:, None] * np.ones((1, 200))
    # Uniform noise on [-sqrt(3), sqrt(3)] * level has standard deviation level.
    noisy = smooth + level * np.sqrt(3.0) * rng.uniform(-1.0, 1.0, size=smooth.shape)
    sig, order, inform = fdstep.ecnoise(noisy)
    assert np.mean(inform == 1) > 0.9
    assert np.all((order > 0) == (inform == 1))
    assert 0.5 < float(np.nanmedian(sig)) / level < 2.0


def test_ecnoise_reports_a_spacing_too_large_for_a_smooth_line():
    t = np.linspace(-0.4, 0.4, 9)
    sig, order, inform = fdstep.ecnoise(np.exp(t))
    assert inform[0] == 3 and order[0] == 0 and np.isnan(sig[0])


def test_ecnoise_reports_a_spacing_too_small_for_a_constant():
    sig, _order, inform = fdstep.ecnoise(np.full(9, 0.25))
    assert inform[0] == 2 and np.isnan(sig[0])


def test_gradient_noise_is_roundoff_on_a_polynomial():
    raw = _quartic()
    worst, rows = fdstep.gradient_noise(raw, np.array([[0.3, -0.7, 1.1]]), 1e-3, 1)
    assert worst < 1e-14
    assert rows[0]["components"] == 3 * 3
    assert rows[0]["detected"] > 0


def test_gradient_noise_shrinks_a_spacing_that_is_too_large():
    rng = np.random.default_rng(3)
    level = 1e-9

    def raw(x, deriv):
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        g = np.sin(3.0 * x) + level * np.sqrt(3.0) * rng.uniform(
            -1.0, 1.0, size=x.shape
        )
        return np.zeros(x.shape[0]), g, None

    worst, rows = fdstep.gradient_noise(raw, np.array([[0.3, -0.7]]), 0.5, 2)
    assert rows[0]["detected"] == 4
    assert min(rows[0]["spacings"]) < 0.5
    assert 0.5 < worst / level < 4.0


def test_optimal_step_balances_the_bound():
    delta, g5 = 2e-12, 100.0
    h = fdstep.optimal_step(delta, g5)

    def bound(s):
        return s**4 * g5 / 30.0 + 1.5 * delta / s

    assert bound(h) <= bound(0.9 * h) and bound(h) <= bound(1.1 * h)
    assert h == pytest.approx((11.25 * delta / g5) ** 0.2)


def test_true_potential_five_point_hessian():
    from gpr_optim.instanton.solve import TruePotential

    a = np.array([0.5, 1.5, 2.0])
    raw, hess = _sextic(a)
    x = np.array([[0.2, -0.4, 0.6], [0.1, 0.3, -0.5]])
    pot = TruePotential(raw, step=1e-3, stencil=5)
    _, _, h = pot.pes(x, 2)
    assert pot.displaced_gradients == 4 * 3 * 2
    for i in range(2):
        assert np.max(np.abs(h[i] - hess(x[i]))) < 1e-8


def test_true_potential_default_stays_three_point():
    from gpr_optim.instanton.solve import TruePotential

    raw = _quartic()
    pot = TruePotential(raw, step=1e-3)
    pot.pes(np.array([[0.3, -0.7, 1.1]]), 2)
    assert pot.stencil == 3
    assert pot.displaced_gradients == 2 * 3
