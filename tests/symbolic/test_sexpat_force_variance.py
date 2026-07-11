import sympy as sp


def test_sexpat_kernel_hessian_gives_force_variance_identity():
    """For k(x, x') = sf2 * exp(-1/2 * sum_p (d_p(x)-d_p(x'))^2 / l_p^2), the
    prior variance of a directional derivative observable dE/dc at x is the
    mixed partial d^2k/dx_c dx'_c evaluated on the diagonal x'=x. Verify this
    reduces to sf2 * sum_p (dd_p/dc)^2 / l_p^2 for two generic descriptor
    functions d1(c), d2(c) of a single Cartesian coordinate c.
    """
    c, cp = sp.symbols("c cp", real=True)
    sf2, l1, l2 = sp.symbols("sf2 l1 l2", positive=True)
    d1 = sp.Function("d1")
    d2 = sp.Function("d2")

    f = (d1(c) - d1(cp)) ** 2 / l1**2 + (d2(c) - d2(cp)) ** 2 / l2**2
    k = sf2 * sp.exp(-f / 2)

    hessian_diag = sp.diff(k, c, cp).subs(cp, c)
    expected = sf2 * (
        sp.diff(d1(c), c) ** 2 / l1**2 + sp.diff(d2(c), c) ** 2 / l2**2
    )

    assert sp.simplify(hessian_diag - expected) == 0


def test_cross_descriptor_terms_vanish_on_the_diagonal():
    """The single-descriptor identity generalizes additively: with N
    descriptors the diagonal Hessian is exactly the sum of per-descriptor
    contributions, with no cross terms between distinct descriptors p, q.
    Each bracket (d_p(x)-d_p(x')) vanishes at x'=x, so any term retaining an
    undifferentiated bracket factor drops out; only terms where both the dx
    and dx' derivative land on the same descriptor survive. Verify for N=3.
    """
    c, cp = sp.symbols("c cp", real=True)
    sf2 = sp.symbols("sf2", positive=True)
    ls = sp.symbols("l1 l2 l3", positive=True)
    ds = [sp.Function(f"d{i + 1}") for i in range(3)]

    f = sum((d(c) - d(cp)) ** 2 / l**2 for d, l in zip(ds, ls))
    k = sf2 * sp.exp(-f / 2)
    hessian_diag = sp.diff(k, c, cp).subs(cp, c)

    expected = sf2 * sum(sp.diff(d(c), c) ** 2 / l**2 for d, l in zip(ds, ls))
    assert sp.simplify(hessian_diag - expected) == 0


def test_inverse_distance_descriptor_derivative_is_bounded_by_inverse_square_distance():
    """d_p = 1/r_p for the SExpAt pairtype descriptor, r_p = |R_i - R_j|. For
    a single Cartesian coordinate c of one of the pair's two atoms,
    dd_p/dc = -Delta_c / r_p^3 where Delta_c is the corresponding coordinate
    difference. Since |Delta_c| <= r_p (Delta_c is one Cartesian component of
    a vector of norm r_p), |dd_p/dc| <= 1/r_p^2, with equality exactly when
    the pair vector is aligned along c. This tight bound is the
    "descriptor-derivative magnitude" used by
    funcmin::mapForceImpliedSignalVariance (gpr/ml/MapObjective.h) in place
    of the exact per-pair value, since the pairtype-to-atom-pair map is not
    available at the SCG anchor layer.
    """
    xi, yi, zi, xj, yj, zj = sp.symbols("xi yi zi xj yj zj", real=True)
    r = sp.sqrt((xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2)
    d = 1 / r

    dd_dxi = sp.diff(d, xi)
    expected = -(xi - xj) / r**3
    assert sp.simplify(dd_dxi - expected) == 0

    # Bond aligned along c: |Delta_c| == r_p, so the bound is tight.
    aligned = {xi: 1.0, yi: 0.0, zi: 0.0, xj: 0.0, yj: 0.0, zj: 0.0}
    r_aligned = r.subs(aligned)
    bound_aligned = 1 / r_aligned**2
    magnitude_aligned = sp.Abs(dd_dxi.subs(aligned))
    assert sp.simplify(magnitude_aligned - bound_aligned) == 0

    # Off-axis geometry: |Delta_c| < r_p, so the bound is strict.
    off_axis = {xi: 1.0, yi: 1.0, zi: 0.0, xj: 0.0, yj: 0.0, zj: 0.0}
    r_off_axis = r.subs(off_axis)
    bound_off_axis = 1 / r_off_axis**2
    magnitude_off_axis = sp.Abs(dd_dxi.subs(off_axis))
    assert magnitude_off_axis < bound_off_axis
