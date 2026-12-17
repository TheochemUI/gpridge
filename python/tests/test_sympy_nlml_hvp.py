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
    # The same product, written as one exponential so the chart below has
    # a single squared-exponential atom.
    off = sp.exp(sp.expand(sp.log(off)))
    kernel = sp.Matrix([[magnitude + noise, off], [off, magnitude + noise]])
    observations = sp.Matrix([1, sp.Rational(-1, 2)])
    parameters = (theta0, theta1)
    direction = (sp.Rational(1, 5), sp.Rational(-2, 5))
    # _nlml of a generic equal-diagonal kernel is a short rational
    # function of the two entries. Substitute this kernel into that
    # function so later derivatives stay in that form.
    diag, offdiag = sp.symbols("diag offdiag")
    nlml = _nlml(
        sp.Matrix([[diag, offdiag], [offdiag, diag]]),
        observations,
    ).subs({diag: kernel[0, 0], offdiag: kernel[0, 1]})

    # U = exp(theta0), V = exp(-2 theta1), E = exp(-V/8). Cancel once in
    # these atoms instead of simplifying the expanded exponentials.
    U, E, V = sp.symbols("U E V", positive=True)

    def reduce_exp(expr):
        reduced = sp.together(expr).expand(exp=True)
        reduced = reduced.subs(sp.exp(-sp.exp(-2 * theta1) / 8), E)
        reduced = reduced.subs(sp.exp(theta0), U)
        reduced = reduced.subs(sp.exp(-2 * theta1), V)
        reduced = reduced.subs(sp.exp(2 * theta1), 1 / V)
        if reduced.atoms(sp.exp) or reduced.free_symbols & {theta0, theta1, eps}:
            raise RuntimeError("squared-exponential expression did not reduce")
        return sp.cancel(reduced)

    atom_derivative = {
        symbol: [reduce_exp(sp.diff(value, parameter)) for parameter in parameters]
        for symbol, value in {
            U: sp.exp(theta0),
            E: sp.exp(-sp.exp(-2 * theta1) / 8),
            V: sp.exp(-2 * theta1),
        }.items()
    }

    def d_theta(expr, index):
        return sp.cancel(
            sum(
                sp.diff(expr, symbol) * atom_derivative[symbol][index]
                for symbol in (U, E, V)
            )
        )

    grads = [reduce_exp(sp.diff(nlml, parameter)) for parameter in parameters]
    reduced = kernel.applyfunc(reduce_exp)
    inverse = sp.simplify(reduced.inv())
    alpha = sp.simplify(inverse * observations)

    def d_matrix(mat, index):
        return mat.applyfunc(lambda entry, index=index: d_theta(entry, index))

    first = [d_matrix(reduced, j) for j in range(2)]
    directional = sp.simplify(
        sum((direction[j] * first[j] for j in range(2)), sp.zeros(2))
    )
    beta = sp.simplify(inverse * (directional * alpha))
    metric = sp.simplify(inverse * directional * inverse)
    # theta + eps v shifts each atom. Differentiating the reduced gradient
    # in eps is d/deps grad NLML(theta + eps v) at eps = 0.
    shifted_atoms = {
        U: U * sp.exp(eps * direction[0]),
        V: V * sp.exp(-2 * eps * direction[1]),
        E: E * sp.exp(-V / 8 * (sp.exp(-2 * eps * direction[1]) - 1)),
    }
    for i in range(len(parameters)):
        mixed = sp.simplify(
            sum(
                (direction[j] * d_matrix(first[j], i) for j in range(2)),
                sp.zeros(2),
            )
        )
        contracted = sp.cancel(
            _component(inverse, alpha, beta, metric, first[i], mixed)
        )
        hessian_row = sp.Matrix([d_theta(grads[i], j) for j in range(len(parameters))])
        assembled = sp.cancel((hessian_row.T * sp.Matrix(direction))[0])
        directional_derivative = sp.cancel(
            sp.diff(grads[i].subs(shifted_atoms), eps).subs(eps, 0)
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
