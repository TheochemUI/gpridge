"""Exact scope of an energy-informed endpoint curvature correction."""

import sympy as sp


def test_cubic_endpoint_and_origin_directional_curvatures():
    t = sp.symbols("t", real=True)
    a, b, c, d = sp.symbols("a b c d", real=True)
    f = a + b * t + c * t**2 + d * t**3
    first = sp.diff(f, t)
    p0, p1 = first.subs(t, 0), first.subs(t, 1)
    eta = 3 * (p0 + p1) - 6 * (f.subs(t, 1) - f.subs(t, 0))
    assert sp.expand(eta) == 3 * d
    assert sp.expand(p1 - p0 + eta - sp.diff(f, t, 2).subs(t, 1)) == 0
    assert sp.expand(p1 - p0 - eta - sp.diff(f, t, 2).subs(t, 0)) == 0
    assert sp.expand(eta.subs(d, 0)) == 0


def test_fourth_derivative_peano_kernel():
    t = sp.symbols("t", real=True)
    # Polynomial witnesses verify the integral identity and its 1/12 bound.
    assert sp.integrate(t**2 * (1 - t), (t, 0, 1)) == sp.Rational(1, 12)
    for degree in range(4, 9):
        f = t**degree
        p0 = sp.diff(f, t).subs(t, 0)
        p1 = sp.diff(f, t).subs(t, 1)
        eta = 3 * (p0 + p1) - 6 * (f.subs(t, 1) - f.subs(t, 0))
        error = sp.diff(f, t, 2).subs(t, 1) - (p1 - p0 + eta)
        integral = sp.integrate(t**2 * (1 - t) * sp.diff(f, t, 4), (t, 0, 1))
        assert sp.simplify(error - integral) == 0


def test_multivariate_interpolant_matches_both_energy_gradient_jets():
    x, z, sx, sz = sp.symbols("x z sx sz", real=True)
    e0, e1, gx, gz, a, b, c = sp.symbols("e0 e1 gx gz a b c", real=True)
    point, step = sp.Matrix([x, z]), sp.Matrix([sx, sz])
    g0, secant = sp.Matrix([gx, gz]), sp.Matrix([[a, b], [b, c]])
    g1 = g0 + secant * step
    squared = step.dot(step)
    t = step.dot(point) / squared
    eta = 3 * (g0 + g1).dot(step) - 6 * (e1 - e0)
    model = e0 + g0.dot(point) + (point.T * secant * point)[0] / 2
    model += eta * (t**3 / 3 - t**2 / 2)
    gradient = sp.Matrix([sp.diff(model, q) for q in point])
    origin = {x: 0, z: 0}
    endpoint = {x: sx, z: sz}
    assert model.subs(origin) == e0
    assert sp.simplify(model.subs(endpoint) - e1) == 0
    assert sp.simplify(gradient.subs(origin) - g0) == sp.zeros(2, 1)
    assert sp.simplify(gradient.subs(endpoint) - g1) == sp.zeros(2, 1)
    correction = eta * step * step.T / squared**2
    assert sp.simplify(sp.hessian(model, point).subs(endpoint) - secant - correction) == sp.zeros(2)


def test_rank_one_leaves_cross_perpendicular_blocks_unchanged():
    sx, sz, eta = sp.symbols("sx sz eta", real=True)
    step = sp.Matrix([sx, sz])
    perpendicular = sp.Matrix([-sz, sx])
    correction = eta * step * step.T / step.dot(step)**2
    assert sp.simplify(correction * perpendicular) == sp.zeros(2, 1)
    assert sp.simplify((step.T * correction * perpendicular)[0]) == 0
    assert sp.simplify((step.T * correction * step)[0] - eta) == 0


def test_rank_one_is_the_minimum_frobenius_scalar_correction():
    sx, sz, eta, a, b, c = sp.symbols("sx sz eta a b c", real=True)
    step = sp.Matrix([sx, sz])
    correction = eta * step * step.T / step.dot(step)**2
    alternative = sp.Matrix([[a, b], [b, c]])
    norm_squared = lambda matrix: sum(value**2 for value in matrix)
    cross = norm_squared(correction + alternative) - norm_squared(correction)
    cross -= norm_squared(alternative)
    contraction = (step.T * alternative * step)[0]
    assert sp.simplify(cross - 2 * eta * contraction / step.dot(step)**2) == 0
    # Every alternative with the same directional constraint has contraction
    # zero, leaving the nonnegative squared Frobenius norm of its difference.


def test_endpoint_data_do_not_determine_transverse_cubic_curvature():
    x, z, h, a, b, transverse = sp.symbols("x z h a b transverse", real=True)
    energy = a * x**2 / 2 + b * z**2 / 2 + x**3 / 6 + x**2 * z
    extra = transverse * x * z**2 / 2
    endpoint = {x: h, z: 0}
    assert extra.subs(endpoint) == 0
    assert sp.Matrix([sp.diff(extra, q) for q in (x, z)]).subs(endpoint) == sp.zeros(2, 1)
    assert sp.hessian(extra, (x, z)).subs(endpoint)[1, 1] == transverse * h
    gradient = sp.Matrix([sp.diff(energy, q) for q in (x, z)])
    y = gradient.subs(endpoint) - gradient.subs({x: 0, z: 0})
    eta = 3 * y.dot(sp.Matrix([h, 0])) - 6 * energy.subs(endpoint)
    assert sp.expand(eta) == h**3 / 2
    assert sp.diff(energy, x, z).subs(endpoint) == 2 * h
    assert y[1] / h == h


def test_mass_weighting_preserves_work_and_uses_mass_metric():
    rx, rz = sp.symbols("rx rz", positive=True)
    sx, sz, gx, gz, eta = sp.symbols("sx sz gx gz eta", real=True)
    root = sp.diag(rx, rz)
    step, gradient = sp.Matrix([sx, sz]), sp.Matrix([gx, gz])
    weighted_step, weighted_gradient = root * step, root.inv() * gradient
    assert sp.simplify(weighted_step.dot(weighted_gradient) - step.dot(gradient)) == 0
    squared = weighted_step.dot(weighted_step)
    weighted_correction = eta * weighted_step * weighted_step.T / squared**2
    cartesian_correction = root * weighted_correction * root
    expected = eta * root**2 * step * step.T * root**2 / squared**2
    assert sp.simplify(cartesian_correction - expected) == sp.zeros(2)
    assert sp.simplify((step.T * cartesian_correction * step)[0] - eta) == 0


def test_quantization_sensitivity_has_only_derived_coefficients():
    sx, sz, g0x, g0z, g1x, g1z, e0, e1 = sp.symbols(
        "sx sz g0x g0z g1x g1z e0 e1", real=True
    )
    eta = 3 * ((g0x + g1x) * sx + (g0z + g1z) * sz) - 6 * (e1 - e0)
    assert [sp.diff(eta, q) for q in (g0x, g0z, g1x, g1z, e0, e1)] == [
        3 * sx, 3 * sz, 3 * sx, 3 * sz, 6, -6
    ]
    assert eta.subs({sx: 1, sz: 0, g0x: 0, g0z: 0, g1x: 1, g1z: 0,
                     e0: 2**60, e1: 2**60}) == 3
    # A binary64 rounding cell at 2**60 has half-width 2**7 on its wider side.
    assert 3 < 6 * (2**7 + 2**7)
