"""Exact identities for differentiated conditional kernel expansions."""

import sympy as sp


def test_gaussian_hermite_directional_derivative():
    q = sp.Matrix(sp.symbols("q0:2", real=True))
    z = sp.Matrix(sp.symbols("z0:2", real=True))
    b = sp.Matrix(sp.symbols("b0:2", real=True))
    v = sp.Matrix(sp.symbols("v0:2", real=True))
    a, c, magnitude = sp.symbols("a c magnitude", real=True)
    delta = z - q
    kernel = magnitude * sp.exp(-c * delta.dot(delta) / 2)
    scalar = a - c * delta.dot(b)
    mean = kernel * scalar
    gradient = c * kernel * (delta * scalar + b)
    assert sp.simplify(sp.Matrix([sp.diff(mean, x) for x in q]) - gradient) == sp.zeros(
        2, 1
    )
    action = (
        c
        * kernel
        * (c * delta.dot(v) * (delta * scalar + b) - v * scalar + c * delta * v.dot(b))
    )
    assert sp.simplify(gradient.jacobian(q) * v - action) == sp.zeros(2, 1)
    assert sp.simplify(gradient.jacobian(q) - gradient.jacobian(q).T) == sp.zeros(2)


def test_conditional_mean_coefficients_include_output_scaling():
    kx = sp.Matrix(1, 2, sp.symbols("kx0:2"))
    ka = sp.Matrix(1, 2, sp.symbols("ka0:2"))
    residual = sp.Matrix(1, 2, sp.symbols("kr0:2"))
    inverse = sp.Matrix(2, 2, sp.symbols("s0:4"))
    cross = sp.Matrix(2, 2, sp.symbols("c0:4"))
    alpha = sp.Matrix(sp.symbols("alpha0:2"))
    weights = sp.Matrix(sp.symbols("w0:2"))
    scale, prior = sp.symbols("scale prior")
    original = (
        prior
        + (
            scale * kx * alpha
            + (scale**2 * (ka - kx * inverse * cross) + residual) * weights
        )[0]
    )
    folded = (
        prior
        + (
            kx * (scale * alpha - scale**2 * inverse * cross * weights)
            + ka * (scale**2 * weights)
            + residual * weights
        )[0]
    )
    assert sp.expand(original - folded) == 0


if __name__ == "__main__":
    test_gaussian_hermite_directional_derivative()
    test_conditional_mean_coefficients_include_output_scaling()
    print("Verified Gaussian Hermite Hessian and conditional mean coefficients")
