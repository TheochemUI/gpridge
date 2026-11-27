"""Exact identities behind the measured partitioned-RFO walk's model.

The walk carries a symmetric model Hessian, updates it by Bofill from each
measured gradient change, predicts the energy change of a step from the
quadratic model, and accepts the step when the measured change departs
from the modelled one by no more than the energy a converged force makes
over the step. These identities fix what each of those pieces guarantees.
"""

import sympy as sp


def _symmetric(prefix, n=3):
    entries = {}
    for i in range(n):
        for j in range(i, n):
            entries[(i, j)] = entries[(j, i)] = sp.Symbol(f"{prefix}{i}{j}", real=True)
    return sp.Matrix(n, n, lambda i, j: entries[(i, j)])


def _bofill(model, s, y):
    residual = y - model * s
    ss = (s.T * s)[0]
    rs = (residual.T * s)[0]
    rr = (residual.T * residual)[0]
    phi = rs**2 / (rr * ss)
    return (1 - phi) * (
        (residual * s.T + s * residual.T) / ss - rs / ss**2 * s * s.T
    ) + phi * (residual * residual.T) / rs


def test_bofill_update_is_a_symmetric_secant_update():
    model = _symmetric("b")
    s = sp.Matrix(sp.symbols("s0:3", real=True))
    y = sp.Matrix(sp.symbols("y0:3", real=True))
    update = _bofill(model, s, y)
    assert ((model + update) * s - y).applyfunc(sp.cancel) == sp.zeros(3, 1)
    assert (update - update.T).applyfunc(sp.cancel) == sp.zeros(3, 3)


def test_quadratic_model_predicts_energy_and_gradient_change_exactly():
    model = _symmetric("b")
    g = sp.Matrix(sp.symbols("g0:3", real=True))
    x = sp.Matrix(sp.symbols("x0:3", real=True))
    w = sp.Matrix(sp.symbols("w0:3", real=True))

    def energy(point):
        return (g.T * point)[0] + sp.Rational(1, 2) * (point.T * model * point)[0]

    gradient_at_x = g + model * x
    predicted = (gradient_at_x.T * w)[0] + sp.Rational(1, 2) * (w.T * model * w)[0]
    assert sp.expand(energy(x + w) - energy(x) - predicted) == 0
    gradient_change = (g + model * (x + w)) - gradient_at_x
    assert (gradient_change - model * w).applyfunc(sp.expand) == sp.zeros(3, 1)


def test_energy_allowance_crossover_is_independent_of_the_curvature():
    # A cubic or quartic term beyond the quadratic model leaves an error
    # that does not depend on the modelled curvature k. The two-sided test
    # compares that error with the allowance tol * d, so it cannot reject a
    # step shorter than the crossover, whatever k is.
    d, k, c, q, tol = sp.symbols("d k c q tol", positive=True)
    half = sp.Rational(1, 2)
    cubic_error = sp.simplify(half * k * d**2 + c * d**3 / 6 - half * k * d**2)
    assert sp.simplify(cubic_error - c * d**3 / 6) == 0
    assert (
        sp.simplify((c * d**3 / 6 - tol * d) - (c * d / 6) * (d**2 - 6 * tol / c)) == 0
    )
    crossover = sp.sqrt(6 * tol / c)
    assert sp.simplify(c * crossover**3 / 6 - tol * crossover) == 0
    quartic_error = sp.simplify(half * k * d**2 + q * d**4 / 24 - half * k * d**2)
    assert sp.simplify(quartic_error - q * d**4 / 24) == 0
    quartic_crossover = (24 * tol / q) ** sp.Rational(1, 3)
    assert sp.simplify(q * quartic_crossover**4 / 24 - tol * quartic_crossover) == 0


def test_arrowhead_secular_equation_in_the_gap_form():
    # The minimized partition of the restricted step solves the lowest
    # eigenvalue mu of the arrowhead [[0, a^T], [a, diag(b)]] through
    # delta - b_1 = sum_i a_i^2 / (b_i - b_1 + delta) with delta = b_1 - mu.
    mu, delta = sp.symbols("mu delta", real=True)
    b = sp.symbols("b0:3", real=True)
    a = sp.symbols("a0:3", real=True)
    arrowhead = sp.Matrix(
        [
            [0, a[0], a[1], a[2]],
            [a[0], b[0], 0, 0],
            [a[1], 0, b[1], 0],
            [a[2], 0, 0, b[2]],
        ]
    )
    determinant = sp.expand((arrowhead - mu * sp.eye(4)).det())
    product = (b[0] - mu) * (b[1] - mu) * (b[2] - mu)
    secular = sp.expand(
        sp.cancel((-mu - sum(ai**2 / (bi - mu) for ai, bi in zip(a, b))) * product)
    )
    assert sp.expand(determinant - secular) == 0
    characteristic = mu - sum(ai**2 / (mu - bi) for ai, bi in zip(a, b))
    gap_form = (delta - b[0]) - sum(ai**2 / (bi - b[0] + delta) for ai, bi in zip(a, b))
    assert sp.simplify(characteristic.subs(mu, b[0] - delta) + gap_form) == 0


def test_negative_definite_two_by_two_restriction_forces_two_negative_eigenvalues():
    # Courant-Fischer: the larger eigenvalue of the restriction of A to an
    # orthonormal pair bounds the second-smallest eigenvalue of A from
    # above. Checked exactly on a rational instance where the restriction
    # is negative definite.
    A = sp.Matrix([[-3, 1, 0], [1, -2, 0], [0, 0, 5]])
    u = sp.Matrix([1, 0, 0])
    v = sp.Matrix([0, 1, 0])
    restriction = sp.Matrix(
        [[(u.T * A * u)[0], (u.T * A * v)[0]], [(v.T * A * u)[0], (v.T * A * v)[0]]]
    )
    restricted = sorted(restriction.eigenvals(multiple=True))
    full = sorted(A.eigenvals(multiple=True))
    assert restricted[1] < 0
    assert full[1] <= restricted[1]
    assert sum(1 for value in full if value < 0) >= 2
