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


def test_inverse_distance_pair_block_hessian_identity():
    xa = sp.Matrix(sp.symbols("xa0:3", real=True))
    xb = sp.Matrix(sp.symbols("xb0:3", real=True))
    va = sp.Matrix(sp.symbols("va0:3", real=True))
    vb = sp.Matrix(sp.symbols("vb0:3", real=True))
    w = sp.Symbol("w", real=True)

    delta = xb - xa
    r2 = (delta.T * delta)[0]
    r = sp.sqrt(r2)
    phi = w / r

    coords = list(xa) + list(xb)
    v = sp.Matrix(list(va) + list(vb))
    full_hessian_v = sp.hessian(phi, coords) * v

    pair_block = w * (3 * (delta * delta.T) / r**5 - sp.eye(3) / r**3)
    dv = va - vb
    block_action = sp.Matrix(list(pair_block * dv) + list(-pair_block * dv))
    r_sym = sp.Symbol("r_sym", positive=True)
    diff_pair = (full_hessian_v - block_action).subs(r, r_sym)
    for e in diff_pair:
        num = sp.expand(sp.numer(sp.together(e)))
        assert sp.rem(num, r_sym**2 - r2, r_sym) == 0

    # Moving-frozen pair (vb = 0): action on moving atom a is pair_block * va.
    frozen_hessian_va = (sp.hessian(phi, list(xa)) * va - pair_block * va).subs(
        r, r_sym
    )
    for e in frozen_hessian_va:
        num = sp.expand(sp.numer(sp.together(e)))
        assert sp.rem(num, r_sym**2 - r2, r_sym) == 0


def test_matern52_hermite_gradient_and_hessian_vector_identity():
    d1, d2 = sp.symbols("d1 d2", real=True)
    g1, g2, v1, v2 = sp.symbols("g1 g2 v1 v2", real=True)
    w_e = sp.Symbol("w_e", real=True)
    sf2, rho, r_sym = sp.symbols("sf2 rho r_sym", positive=True)

    delta = sp.Matrix([d1, d2])
    g = sp.Matrix([g1, g2])
    v = sp.Matrix([v1, v2])

    r2 = d1**2 + d2**2
    r = sp.sqrt(r2)
    u = rho * r
    k = sf2 * (1 + u + u**2 / 3) * sp.exp(-u)

    # Covariance with training gradient channel d/dz k(q - z) = -d/ddelta k(delta)
    # contracted with g:
    grad_z_k = -sp.Matrix([k]).jacobian([d1, d2]).T
    mu = w_e * k + (grad_z_k.T * g)[0]

    exact_grad = sp.Matrix([mu]).jacobian([d1, d2]).T
    exact_hvp = exact_grad.jacobian([d1, d2]) * v

    exp_term = sf2 * sp.exp(-u)
    phi = exp_term * (rho**2 / 3) * (1 + u)
    psi = exp_term * (rho**4 / 3)
    chi = rho * psi / r
    dg = (delta.T * g)[0]
    s1 = w_e * phi + psi * dg
    s2 = w_e * psi + chi * dg

    closed_grad = -s1 * delta + phi * g
    dv = (delta.T * v)[0]
    gv = (g.T * v)[0]
    closed_hvp = -s1 * v + (s2 * dv - psi * gv) * delta - psi * dv * g

    grad_diff = (exact_grad - closed_grad).subs(r, r_sym)
    hvp_diff = (exact_hvp - closed_hvp).subs(r, r_sym)
    for e in list(grad_diff) + list(hvp_diff):
        num = sp.expand(sp.numer(sp.together(e)))
        assert sp.rem(num, r_sym**2 - r2, r_sym) == 0


if __name__ == "__main__":
    test_hssvd_dual_force_contraction_hessian_vector_identity()
    test_hssvd_dual_energy_hessian_vector_identity()
    test_hssvd_dual_operator_is_symmetric_and_linear()
    test_inverse_distance_pair_block_hessian_identity()
    test_matern52_hermite_gradient_and_hessian_vector_identity()
    print("Verified Hermite contractions and symmetric linear Cartesian Hessian")
