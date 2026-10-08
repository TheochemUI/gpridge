#!/usr/bin/env python3
"""Exact factor, precision and conditional likelihood-gradient identities."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main():
    lower = sp.Matrix([[2, 0, 0], [sp.Rational(1, 3), 3, 0], [1, -2, 4]])
    covariance = lower * lower.T
    precision = lower.inv().T * lower.inv()
    assert precision * covariance == sp.eye(3)
    theta = sp.symbols("theta", positive=True)
    direction = sp.Matrix([1, -2, 3])
    derivative = direction * direction.T
    kernel = covariance + theta * derivative
    residual = sp.Matrix([2, 1, -1])
    alpha = kernel.inv() * residual
    objective = (sp.log(kernel.det()) + residual.dot(alpha)) / 2
    weight = kernel.inv() - alpha * alpha.T
    assert (
        sp.simplify(sp.diff(objective, theta) - sp.trace(weight * derivative) / 2) == 0
    )
    anchors, cross, query = kernel[:2, :2], kernel[:2, 2:], kernel[2:, 2:]
    conditional = query - cross.T * anchors.inv() * cross
    assert sp.simplify(conditional.inv()[0] - kernel.inv()[2, 2]) == 0

    transport = (-anchors.inv() * cross).col_join(sp.eye(1))
    transported_derivative = transport.T * derivative * transport
    assert sp.simplify(conditional.diff(theta) - transported_derivative) == sp.zeros(1)
    q = sp.symbols("weight", real=True)
    adjoint = transport * sp.Matrix([[q]]) * transport.T
    dense_product = sum(adjoint.multiply_elementwise(derivative))
    # Row selections partition the Frobenius contraction without dropping
    # any off-diagonal covariance term.
    streamed_product = sum(
        sum(
            adjoint[first : first + 1, :].multiply_elementwise(
                derivative[first : first + 1, :]
            )
        )
        for first in range(3)
    )
    assert sp.simplify(dense_product - streamed_product) == 0
    assert sp.simplify(dense_product - q * conditional.diff(theta)[0]) == 0

    # A fitted anchor square root defines the same conditioning operator
    # through two triangular solves; ownership does not change its covariance.
    a, b = sp.symbols("a b", positive=True)
    c, u, v = sp.symbols("c u v", real=True)
    fitted_lower = sp.Matrix([[a, 0], [c, b]])
    fitted_anchor = fitted_lower * fitted_lower.T
    anchor_query = sp.Matrix([u, v])
    transferred_weights = fitted_lower.T.inv() * fitted_lower.inv() * anchor_query
    assert sp.simplify(
        transferred_weights - fitted_anchor.inv() * anchor_query
    ) == sp.zeros(2, 1)
    query_variance = sp.symbols("q", real=True)
    from_factor = query_variance - (anchor_query.T * transferred_weights)[0]
    from_covariance = (
        query_variance - (anchor_query.T * fitted_anchor.inv() * anchor_query)[0]
    )
    assert sp.simplify(from_factor - from_covariance) == 0
    for parameter in (a, b, c, u, v):
        assert sp.simplify(sp.diff(from_factor - from_covariance, parameter)) == 0

    # Contracting a scalar observation functional before the triangular solve
    # retains its posterior quadratic form and all cross-channel terms.
    coefficients = sp.Matrix(sp.symbols("w0:3", real=True))
    cross = sp.Matrix(2, 3, sp.symbols("k0:6", real=True))
    contracted = fitted_lower.inv() * (cross * coefficients)
    expanded = (fitted_lower.inv() * cross) * coefficients
    assert sp.simplify(contracted - expanded) == sp.zeros(2, 1)
    assert (
        sp.simplify(
            contracted.dot(contracted)
            - (coefficients.T * cross.T * fitted_anchor.inv() * cross * coefficients)[0]
        )
        == 0
    )
    # Marginal and rectangular posterior moments share the query whitening.
    query_cross = cross[:, :1]
    active_cross = cross[:, 1:]
    whitened = fitted_lower.inv() * query_cross
    action = fitted_lower.T.inv() * whitened
    assert sp.simplify(
        action.T * active_cross - query_cross.T * fitted_anchor.inv() * active_cross
    ) == sp.zeros(1, 2)
    assert sp.simplify(
        whitened.T * whitened - query_cross.T * fitted_anchor.inv() * query_cross
    ) == sp.zeros(1, 1)
    print(
        "Exact Cholesky precision, likelihood gradient and Schur identities verified."
    )


if __name__ == "__main__":
    main()
