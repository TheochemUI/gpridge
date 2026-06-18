import sympy as sp


def test_force_difference_curvature_equals_rayleigh_quotient():
    eps = sp.symbols("eps", positive=True)
    h11, h12, h22 = sp.symbols("h11 h12 h22", real=True)
    g1, g2, u1, u2 = sp.symbols("g1 g2 u1 u2", real=True)

    H = sp.Matrix([[h11, h12], [h12, h22]])
    g = sp.Matrix([g1, g2])
    u = sp.Matrix([u1, u2])

    force0 = -g
    force_eps = -(g + eps * H * u)
    fd_curvature = ((-force_eps + force0).dot(u)) / eps
    rayleigh_curvature = (u.T * H * u)[0]

    assert sp.simplify(fd_curvature - rayleigh_curvature) == 0


def test_band_rayleigh_quotient_is_sum_over_image_blocks():
    h1, h2, h3, h4 = sp.symbols("h1 h2 h3 h4", real=True)
    c1, c2 = sp.symbols("c1 c2", real=True)
    u1, u2, u3, u4 = sp.symbols("u1 u2 u3 u4", real=True)

    H1 = sp.Matrix([[h1, c1], [c1, h2]])
    H2 = sp.Matrix([[h3, c2], [c2, h4]])
    H = sp.diag(H1, H2)
    u = sp.Matrix([u1, u2, u3, u4])

    block_sum = (sp.Matrix([u1, u2]).T * H1 * sp.Matrix([u1, u2]))[0]
    block_sum += (sp.Matrix([u3, u4]).T * H2 * sp.Matrix([u3, u4]))[0]
    band_curvature = (u.T * H * u)[0]

    assert sp.simplify(band_curvature - block_sum) == 0


def test_positive_rayleigh_curvature_has_reciprocal_inverse_scale():
    kappa = sp.symbols("kappa", positive=True)

    assert sp.simplify(kappa * (1 / kappa) - 1) == 0
