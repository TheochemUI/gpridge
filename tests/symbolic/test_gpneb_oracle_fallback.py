import sympy as sp


def test_oracle_fallback_decreases_quadratic_force_norm():
    lam, r, delta = sp.symbols("lam r delta", positive=True)

    force_norm_sq_before = lam**2 * r**2
    force_norm_sq_after = lam**2 * (r - delta) ** 2
    decrease = sp.factor(force_norm_sq_before - force_norm_sq_after)

    assert decrease == lam**2 * delta * (2 * r - delta)
    assert sp.simplify(decrease.subs(delta, r) - lam**2 * r**2) == 0
