import sympy as sp


def _eval_g1(r_vec, k_val):
    return -2 * k_val * r_vec


def _eval_G2(r_vec, k_val):
    m = r_vec.rows
    return k_val * (-2 * sp.eye(m) + 4 * r_vec * r_vec.T)


def _eval_G3(r_vec, k_val, u_vec):
    m = r_vec.rows
    ru = (r_vec.T * u_vec)[0]
    return k_val * (
        4 * ru * sp.eye(m)
        + 4 * (u_vec * r_vec.T + r_vec * u_vec.T)
        - 8 * ru * r_vec * r_vec.T
    )


def _eval_G4(r_vec, k_val, u_vec, v_vec):
    m = r_vec.rows
    ru = (r_vec.T * u_vec)[0]
    rv = (r_vec.T * v_vec)[0]
    uv = (u_vec.T * v_vec)[0]
    return k_val * (
        (4 * uv - 8 * ru * rv) * sp.eye(m)
        + 4 * (u_vec * v_vec.T + v_vec * u_vec.T)
        - 8 * rv * (u_vec * r_vec.T + r_vec * u_vec.T)
        - 8 * ru * (v_vec * r_vec.T + r_vec * v_vec.T)
        + (16 * ru * rv - 8 * uv) * r_vec * r_vec.T
    )


def test_se_pullback_hvp_and_curvature_covariance_blocks():
    sf2 = sp.symbols("sf2", real=True, positive=True)
    x1, x2, y1, y2, vx1, vx2, wy1, wy2 = sp.symbols(
        "x1 x2 y1 y2 vx1 vx2 wy1 wy2", real=True
    )
    qx = sp.Matrix([x1**2 + x1 * x2, x2**3 - x1])
    qy = sp.Matrix([y1**2 + y1 * y2, y2**3 - y1])
    Jx = qx.jacobian([x1, x2])
    Jy = qy.jacobian([y1, y2])
    vx = sp.Matrix([vx1, vx2])
    wy = sp.Matrix([wy1, wy2])
    px = Jx * vx
    py = Jy * wy
    Jxv = vx1 * sp.diff(Jx, x1) + vx2 * sp.diff(Jx, x2)
    Jyw = wy1 * sp.diff(Jy, y1) + wy2 * sp.diff(Jy, y2)
    sx = Jxv * vx
    sy = Jyw * wy

    r = qx - qy
    k = sf2 * sp.exp(-(r.T * r)[0])

    def op_gx(expr):
        return sp.Matrix([sp.diff(expr, x1), sp.diff(expr, x2)])

    def op_hx(expr):
        return op_gx(expr).jacobian([x1, x2]) * vx

    def op_cx(expr):
        return (vx.T * op_hx(expr))[0]

    def op_gy(expr):
        return sp.Matrix([sp.diff(expr, y1), sp.diff(expr, y2)])

    def op_hy(expr):
        return op_gy(expr).jacobian([y1, y2]) * wy

    def op_cy(expr):
        return (wy.T * op_hy(expr))[0]

    g1 = _eval_g1(r, k)
    G2 = _eval_G2(r, k)
    G3_px = _eval_G3(r, k, px)
    G3_py = _eval_G3(r, k, py)
    G4_px_py = _eval_G4(r, k, px, py)

    K_E_Hy_f = py.T * G2 * Jy - g1.T * Jyw
    K_G_Hy_f = Jx.T * (G3_py * Jy - G2 * Jyw)
    K_Hx_Hy_f = Jx.T * (G4_px_py * Jy - G3_px * Jyw) + Jxv.T * (
        G3_py * Jy - G2 * Jyw
    )
    K_E_Cy_f = (py.T * G2 * py - g1.T * sy)[0]
    K_G_Cy_f = Jx.T * (G3_py * py - G2 * sy)
    K_Cx_Cy_f = (
        px.T * (G4_px_py * py - G3_px * sy) + sx.T * (G3_py * py - G2 * sy)
    )[0]
    K_Cx_Hy_f = px.T * (G4_px_py * Jy - G3_px * Jyw) + sx.T * (
        G3_py * Jy - G2 * Jyw
    )

    subs = {
        x1: 0.7,
        x2: -0.4,
        y1: -0.3,
        y2: 0.9,
        vx1: 0.6,
        vx2: -0.8,
        wy1: -0.5,
        wy2: 0.7,
        sf2: 2.3,
    }
    K_E_Hy_true = op_hy(k).T
    K_G_Hy_true = sp.Matrix.hstack(*[op_gx(e) for e in op_hy(k)])
    K_Hx_Hy_true = sp.Matrix.hstack(*[op_hx(e) for e in op_hy(k)])
    K_E_Cy_true = op_cy(k)
    K_G_Cy_true = op_gx(op_cy(k))
    K_Cx_Cy_true = op_cx(op_cy(k))
    K_Cx_Hy_true = sp.Matrix([[op_cx(e) for e in op_hy(k)]])

    for true_val, formula_val in [
        (K_E_Hy_true, K_E_Hy_f),
        (K_G_Hy_true, K_G_Hy_f),
        (K_Hx_Hy_true, K_Hx_Hy_f),
        (K_G_Cy_true, K_G_Cy_f),
        (K_Cx_Hy_true, K_Cx_Hy_f),
    ]:
        err = float((true_val.subs(subs) - formula_val.subs(subs)).evalf().norm())
        ref = max(1.0, float(true_val.subs(subs).evalf().norm()))
        assert err / ref < 1e-14

    for true_val, formula_val in [
        (K_E_Cy_true, K_E_Cy_f),
        (K_Cx_Cy_true, K_Cx_Cy_f),
    ]:
        err = abs(float((true_val - formula_val).subs(subs).evalf()))
        ref = max(1.0, abs(float(true_val.subs(subs).evalf())))
        assert err / ref < 1e-14


def test_matern52_radial_hessian_vector_identity():
    d1, d2, b1, b2, v1, v2, wE, rho, sf2 = sp.symbols(
        "d1 d2 b1 b2 v1 v2 wE rho sf2", real=True, positive=True
    )
    delta = sp.Matrix([d1, d2])
    b = sp.Matrix([b1, b2])
    v = sp.Matrix([v1, v2])
    r = sp.sqrt(d1**2 + d2**2)
    scaled = rho * r
    decay = sp.exp(-scaled)
    k = sf2 * (1 + scaled + scaled**2 / 3) * decay
    phi = sf2 * (rho**2 / 3) * (1 + scaled) * decay
    psi = sf2 * (rho**4 / 3) * decay

    m = wE * k + phi * (delta.T * b)[0]
    grad_true = sp.Matrix([sp.diff(m, d1), sp.diff(m, d2)])
    hv_true = grad_true.jacobian([d1, d2]) * v

    db = (delta.T * b)[0]
    dv = (delta.T * v)[0]
    vb = (v.T * b)[0]
    grad_formula = phi * b - (wE * phi + psi * db) * delta
    hv_formula = (
        -(wE * phi + psi * db) * v
        + (wE * psi * dv - psi * vb + (rho * psi / r) * db * dv) * delta
        - psi * dv * b
    )
    assert sp.simplify(grad_true - grad_formula) == sp.zeros(2, 1)
    assert sp.simplify(hv_true - hv_formula) == sp.zeros(2, 1)


def test_schur_complement_conditioning_equals_joint_solve():
    a, b, c, d, y1, y2, k1, k2 = sp.symbols("a b c d y1 y2 k1 k2", real=True)
    # 2x2 block matrix [[a, b], [b, c]] with a > 0, S = c - b^2/a > 0
    K_joint = sp.Matrix([[a, b], [b, c]])
    y = sp.Matrix([y1, y2])
    k_star = sp.Matrix([k1, k2])
    mu_joint = (k_star.T * K_joint.inv() * y)[0]

    # Two-stage Schur complement conditioning:
    alpha0 = y1 / a
    mu0_y2 = b * alpha0
    W = b / a
    S = c - b * W
    gamma = (y2 - mu0_y2) / S
    delta_alpha = -W * gamma
    mu_schur = k1 * (alpha0 + delta_alpha) + k2 * gamma
    assert sp.simplify(mu_joint - mu_schur) == 0


if __name__ == "__main__":
    test_se_pullback_hvp_and_curvature_covariance_blocks()
    test_matern52_radial_hessian_vector_identity()
    test_schur_complement_conditioning_equals_joint_solve()
    print("All curvature operator and Schur-complement identities verified.")
