"""Algebra of a regular restricted partition and its Cartesian radius."""

import sympy as sp


def test_scaled_augmented_eigenvector_equations():
    b, g, c, s, t = sp.symbols("b g c s t", nonzero=True, real=True)
    mu = c**2 * g * s
    vector = sp.Matrix([c * s * t, t])
    augmented = sp.Matrix([[b / c, g], [g, 0]])
    residual = sp.simplify(augmented * vector - mu / c * vector)
    assert residual == sp.Matrix([t * (b * s + g - c**2 * g * s**2), 0])


def test_radial_clipping_does_not_preserve_shared_scaling():
    u, v, k = sp.symbols("u v k", nonzero=True, real=True)
    # An unscaled one-dimensional partition obeys b*u + g = g*u**2.
    alpha_u = sp.factor(((u**2 - 1) * k + 1) / (k**2 * u**2))
    alpha_v = sp.factor(((v**2 - 1) * k + 1) / (k**2 * v**2))
    assert sp.factor(alpha_u - alpha_v) == (k - 1) * (u - v) * (u + v) / (
        k**2 * u**2 * v**2
    )
    values = {u: sp.Rational(1, 4), v: -2, k: sp.Rational(1, 2)}
    assert alpha_u.subs(values) == 34
    assert alpha_v.subs(values) == sp.Rational(5, 2)


def test_exact_regular_boundary_partition():
    alpha = sp.Integer(2)
    b = (sp.Rational(-7, 15), sp.Rational(-7, 20))
    step = (sp.Rational(3, 5), sp.Rational(-4, 5))
    shifts = tuple(alpha * value for value in step)
    assert b[0] < b[1] < 0
    assert shifts[0] > max(b[0], 0)
    assert shifts[1] < min(b[1], 0)
    for curvature, value, shift in zip(b, step, shifts, strict=True):
        assert (curvature - shift) * value + 1 == 0
        assert shift**2 - curvature * shift - alpha == 0
    assert sum(value**2 for value in step) == 1


def test_cartesian_constraint_retains_the_mass_metric():
    rotation = sp.Matrix(
        [
            [sp.Rational(3, 5), sp.Rational(-4, 5)],
            [sp.Rational(4, 5), sp.Rational(3, 5)],
        ]
    )
    root_mass = sp.diag(1, 4)
    cartesian_modes = root_mass.inv() * rotation
    modal = sp.Matrix([sp.Rational(3, 5), sp.Rational(4, 5)])
    cartesian = cartesian_modes * modal
    assert rotation.T * rotation == sp.eye(2)
    assert root_mass * cartesian == rotation * modal
    assert (cartesian.T * cartesian)[0] == sp.Rational(17, 125)
    assert (modal.T * modal)[0] == 1
