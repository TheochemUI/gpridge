"""Exact examples delimiting what finite energy/gradient data can certify."""

import sympy as sp


def check_finite_observations_do_not_determine_index():
    x, y = sp.symbols("x y", real=True)
    coordinates = (x, y)
    minimum = (x**2 + y**2) / 2
    saddle = minimum + (x**2 - 1) ** 2
    difference = saddle - minimum
    for location in (-1, 1):
        row = {x: location, y: 0}
        assert difference.subs(row) == 0
        assert all(sp.diff(difference, q).subs(row) == 0 for q in coordinates)
    origin = {x: 0, y: 0}
    assert all(sp.diff(saddle, q).subs(origin) == 0 for q in coordinates)
    assert sp.hessian(minimum, coordinates) == sp.diag(1, 1)
    assert sp.hessian(saddle, coordinates).subs(origin) == sp.diag(-3, 1)
    print("PASS: identical joint observations admit index-zero and index-one points")


def check_soft_stable_mode_controls_displacement():
    x, y = sp.symbols("x y", real=True)
    error = sp.symbols("error", positive=True)
    potential = -x**2 + y**2 / 200
    surrogate = potential - error * y
    location = sp.solve([sp.diff(surrogate, q) for q in (x, y)], (x, y))
    assert location == {x: 0, y: 100 * error}
    hessian = sp.hessian(potential, (x, y))
    assert hessian == sp.diag(-2, sp.Rational(1, 100))
    assert sp.hessian(surrogate, (x, y)) == hessian
    force_error = sp.Matrix([sp.diff(potential - surrogate, q) for q in (x, y)])
    displacement = sp.Matrix([location[x], location[y]])
    assert force_error.norm() == error
    assert displacement.norm() == 100 * error
    assert sp.simplify(displacement.norm() / (error / 2)) == 200
    print("PASS: the smallest absolute curvature controls saddle displacement")


def check_symmetry_does_not_bound_stencil_error():
    x, h = sp.symbols("x h", real=True)
    curvature, quartic = sp.symbols("curvature quartic", positive=True)
    potential = -curvature * x**2 / 2 + quartic * x**4 / 4
    gradient = sp.diff(potential, x)
    stencil = sp.cancel((gradient.subs(x, h) - gradient.subs(x, -h)) / (2 * h))
    assert stencil == -curvature + quartic * h**2
    assert sp.diff(gradient, x).subs(x, 0) == -curvature
    assert stencil.subs({curvature: 1, quartic: 2, h: 1}) == 1
    print("PASS: a symmetric force stencil can give the wrong curvature sign")


def check_derivatives_carry_length_scale_information():
    x, z = sp.symbols("x z", real=True)
    variance, length = sp.symbols("variance length", positive=True)
    kernel = variance * sp.exp(-(x - z) ** 2 / (2 * length**2))
    energy_variance = kernel.subs(z, x)
    gradient_variance = sp.diff(kernel, x, z).subs(z, x)
    assert energy_variance == variance
    assert gradient_variance == variance / length**2
    assert sp.simplify(energy_variance / gradient_variance) == length**2
    assert sp.diff(gradient_variance, length) == -2 * variance / length**3
    print("PASS: joint energy/gradient covariance identifies a scale without row spacing")


if __name__ == "__main__":
    check_finite_observations_do_not_determine_index()
    check_soft_stable_mode_controls_displacement()
    check_symmetry_does_not_bound_stencil_error()
    check_derivatives_carry_length_scale_information()
