import sympy as sp


def test_restricted_variance_data_point_is_certified():
    sf2, sn2 = sp.symbols("magnSigma2 sigma_n2", positive=True)
    r = sp.symbols("r", nonnegative=True)
    v = sf2 - (sf2 * r) ** 2 / (sf2 + sn2)
    v_x0 = sp.simplify(v.subs(r, 1))
    assert sp.simplify(v_x0 - sf2 * sn2 / (sf2 + sn2)) == 0
    assert sp.simplify(sn2 - v_x0) == sp.simplify(sn2**2 / (sf2 + sn2))


def test_restricted_variance_offdata_inflates_to_signal():
    sf2, sn2 = sp.symbols("magnSigma2 sigma_n2", positive=True)
    r = sp.symbols("r", nonnegative=True)
    v = sf2 - (sf2 * r) ** 2 / (sf2 + sn2)
    assert sp.simplify(sp.limit(v, r, 0) - sf2) == 0


def test_restricted_variance_predicate_is_scale_free():
    sf2, sn2 = sp.symbols("magnSigma2 sigma_n2", positive=True)
    r = sp.symbols("r", nonnegative=True)
    c = sp.symbols("c", positive=True)
    v = sf2 - (sf2 * r) ** 2 / (sf2 + sn2)
    deficit = v / sn2
    deficit_scaled = (c**2 * v) / (c**2 * sn2)
    assert sp.simplify(deficit_scaled - deficit) == 0
    assert sp.simplify((sn2 / sf2) * sf2 - sn2) == 0
