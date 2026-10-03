import sympy as sp


def test_hssvd_dual_force_contraction_hessian_vector_identity():
    r1, r2, g1, g2, v1, v2, w = sp.symbols("r1 r2 g1 g2 v1 v2 w", real=True)
    r = sp.Matrix([r1, r2])
    g = sp.Matrix([g1, g2])
    v = sp.Matrix([v1, v2])
    k = sp.exp(-(r.T * r)[0])
    rg = (r.T * g)[0]
    rv = (r.T * v)[0]
    gv = (g.T * v)[0]

    grad = w * (2 * g - 4 * rg * r) * k
    jacobian = grad.jacobian([r1, r2])
    directional = sp.simplify(jacobian * v)

    hessian_form = w * (-4 * rv * g - 4 * gv * r - 4 * rg * v + 8 * rg * rv * r) * k
    assert sp.simplify(directional - hessian_form) == sp.zeros(2, 1)


def test_hssvd_dual_energy_hessian_vector_identity():
    r1, r2, v1, v2, w = sp.symbols("r1 r2 v1 v2 w", real=True)
    r = sp.Matrix([r1, r2])
    v = sp.Matrix([v1, v2])
    k = sp.exp(-(r.T * r)[0])
    rv = (r.T * v)[0]

    grad = w * (-2 * r) * k
    jacobian = grad.jacobian([r1, r2])
    directional = sp.simplify(jacobian * v)

    hessian_form = w * (-2 * v + 4 * rv * r) * k
    assert sp.simplify(directional - hessian_form) == sp.zeros(2, 1)


def test_hssvd_dual_operator_is_symmetric_and_linear():
    r = sp.Matrix(sp.symbols("r1 r2", real=True))
    g = sp.Matrix(sp.symbols("g1 g2", real=True))
    w, k = sp.symbols("w k", real=True)
    rg = (r.T * g)[0]
    hessian = k * (
        (-2 * w - 4 * rg) * sp.eye(2)
        + (4 * w + 8 * rg) * r * r.T
        - 4 * (g * r.T + r * g.T)
    )
    assert sp.simplify(hessian - hessian.T) == sp.zeros(2)
    jacobian = sp.Matrix(2, 3, sp.symbols("j:6", real=True))
    a, b, c, d, e, f = sp.symbols("a b c d e f", real=True)
    descriptor_curvature = sp.Matrix([[a, b, c], [b, d, e], [c, e, f]])
    cartesian = jacobian.T * hessian * jacobian + descriptor_curvature
    assert sp.simplify(cartesian - cartesian.T) == sp.zeros(3)
    left = sp.Matrix(sp.symbols("u:3", real=True))
    right = sp.Matrix(sp.symbols("v:3", real=True))
    alpha, beta = sp.symbols("alpha beta", real=True)
    assert sp.simplify(
        cartesian * (alpha * left + beta * right)
        - alpha * cartesian * left
        - beta * cartesian * right
    ) == sp.zeros(3, 1)


if __name__ == "__main__":
    test_hssvd_dual_force_contraction_hessian_vector_identity()
    test_hssvd_dual_energy_hessian_vector_identity()
    test_hssvd_dual_operator_is_symmetric_and_linear()
    print("Verified Hermite contractions and symmetric linear Cartesian Hessian")
