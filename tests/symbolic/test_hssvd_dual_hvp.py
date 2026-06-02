import sympy as sp


def test_hssvd_dual_force_contraction_hessian_vector_identity():
    r1, r2, g1, g2, v1, v2, w = sp.symbols(
        "r1 r2 g1 g2 v1 v2 w", real=True
    )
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

    hessian_form = w * (
        -4 * rv * g - 4 * gv * r - 4 * rg * v + 8 * rg * rv * r
    ) * k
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
