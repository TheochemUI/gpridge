"""Exact NLML Hessian-vector product.

Hv = d/deps grad NLML(theta + eps v) at eps = 0, contracted as

    (Hv)_i = -1/2 <K_i, A D A> + 1/2 <A, E_i>
             + (K_i alpha) · (A D alpha) - 1/2 alpha^T E_i alpha

with D = sum_j v_j dK/d theta_j and E_i = sum_j v_j d^2K/(d theta_i d theta_j).
The C++ product in gpr/ml/gp/NlmlHessianVector.h uses this contraction.
"""

import sympy as sp


def _nlml(K, y):
    return sp.Rational(1, 2) * (sp.log(K.det()) + (y.T * K.inv() * y)[0])


def _component(inverse, alpha, beta, metric, kernel_derivative, mixed_second):
    rows = inverse.rows
    cols = inverse.cols

    def frobenius(left, right):
        return sum(left[i, j] * right[i, j] for i in range(rows) for j in range(cols))

    quadratic = (kernel_derivative * alpha).dot(beta)
    second_quadratic = (alpha.T * mixed_second * alpha)[0]
    return (
        -sp.Rational(1, 2) * frobenius(metric, kernel_derivative)
        + sp.Rational(1, 2) * frobenius(inverse, mixed_second)
        + quadratic
        - sp.Rational(1, 2) * second_quadratic
    )


def test_component_matches_the_rational_fixture():
    # The same matrices as NlmlHessianVectorTest.ComponentMatchesTheRationalFixture.
    inverse = sp.Matrix(
        [[2, sp.Rational(1, 4)], [sp.Rational(1, 4), sp.Rational(1, 2)]]
    )
    alpha = sp.Matrix([sp.Rational(1, 2), sp.Rational(-1, 4)])
    directional = sp.Matrix(
        [
            [sp.Rational(1, 2), sp.Rational(1, 4)],
            [sp.Rational(1, 4), sp.Rational(-1, 2)],
        ]
    )
    beta = inverse * (directional * alpha)
    metric = inverse * directional * inverse
    kernel = sp.Matrix(
        [
            [sp.Rational(1, 2), sp.Rational(-1, 4)],
            [sp.Rational(-1, 4), sp.Rational(1, 4)],
        ]
    )
    mixed = sp.Matrix(
        [
            [sp.Rational(1, 4), sp.Rational(1, 8)],
            [sp.Rational(1, 8), sp.Rational(-1, 4)],
        ]
    )
    assert _component(inverse, alpha, beta, metric, kernel, mixed) == -sp.Rational(
        125, 1024
    )


def test_hessian_vector_is_the_directional_derivative_of_the_gradient():
    theta0, theta1, eps = sp.symbols("theta0 theta1 eps", real=True)
    magnitude = sp.exp(theta0)
    length = sp.exp(theta1)
    separation = sp.Rational(1, 2)
    off = magnitude * sp.exp(-(separation**2) / (2 * length**2))
    noise = sp.Rational(1, 100)
    kernel = sp.Matrix([[magnitude + noise, off], [off, magnitude + noise]])
    observations = sp.Matrix([1, sp.Rational(-1, 2)])
    nlml = _nlml(kernel, observations)
    parameters = (theta0, theta1)
    direction = (sp.Rational(1, 5), sp.Rational(-2, 5))

    inverse = sp.simplify(kernel.inv())
    alpha = sp.simplify(inverse * observations)
    first = [sp.diff(kernel, parameter) for parameter in parameters]
    directional = sp.simplify(
        sum((direction[j] * first[j] for j in range(2)), sp.zeros(2))
    )
    beta = sp.simplify(inverse * (directional * alpha))
    metric = sp.simplify(inverse * directional * inverse)

    shifted = {
        theta0: theta0 + eps * direction[0],
        theta1: theta1 + eps * direction[1],
    }
    for i, parameter in enumerate(parameters):
        mixed = sp.simplify(
            sum(
                (
                    direction[j] * sp.diff(kernel, parameter, parameters[j])
                    for j in range(2)
                ),
                sp.zeros(2),
            )
        )
        contracted = sp.simplify(
            _component(
                inverse,
                alpha,
                beta,
                metric,
                first[i],
                mixed,
            )
        )
        hessian_row = sp.Matrix(
            [sp.diff(sp.diff(nlml, parameter), other) for other in parameters]
        )
        assembled = sp.simplify((hessian_row.T * sp.Matrix(direction))[0])
        directional_derivative = sp.simplify(
            sp.diff(sp.diff(nlml, parameter).subs(shifted), eps).subs(eps, 0)
        )
        assert sp.simplify(contracted - assembled) == 0
        assert sp.simplify(contracted - directional_derivative) == 0


def test_log_noise_second_derivative_enters_the_product():
    # Trailing hyperparameter is log variance, so d sigma^2 / d theta = sigma^2
    # and d^2 sigma^2 / d theta^2 = sigma^2. Same convention as
    # test_sympy_scg_exact_curvature.py.
    theta, eps = sp.symbols("theta eps", real=True)
    variance = sp.exp(theta)
    kernel = sp.Matrix([[variance + sp.Rational(1, 2)]])
    observations = sp.Matrix([sp.Rational(3, 10)])
    nlml = _nlml(kernel, observations)
    direction = sp.Rational(2, 5)
    inverse = sp.simplify(kernel.inv())
    alpha = sp.simplify(inverse * observations)
    first = sp.diff(kernel, theta)
    second = sp.diff(kernel, theta, theta)
    directional = direction * first
    mixed = direction * second
    contracted = sp.simplify(
        _component(
            inverse,
            alpha,
            inverse * (directional * alpha),
            inverse * directional * inverse,
            first,
            mixed,
        )
    )
    shifted = {theta: theta + eps * direction}
    derivative = sp.simplify(
        sp.diff(sp.diff(nlml, theta).subs(shifted), eps).subs(eps, 0)
    )
    assert sp.simplify(contracted - derivative) == 0
    assert sp.simplify(second[0, 0] - variance) == 0
