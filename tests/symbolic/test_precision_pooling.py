import sympy as sp


def test_precision_pooling_uses_product_gaussian_formula_without_floor():
    mu_g, mu_l = sp.symbols("mu_g mu_l", real=True)
    var_g, var_l = sp.symbols("var_g var_l", positive=True)

    precision_g = 1 / var_g
    precision_l = 1 / var_l
    pooled_var = sp.simplify(1 / (precision_g + precision_l))
    pooled_mu = sp.simplify(
        pooled_var * (precision_g * mu_g + precision_l * mu_l)
    )

    expected_var = sp.simplify(var_g * var_l / (var_g + var_l))
    expected_mu = sp.simplify((mu_g * var_l + mu_l * var_g) / (var_g + var_l))

    assert sp.simplify(pooled_var - expected_var) == 0
    assert sp.simplify(pooled_mu - expected_mu) == 0


def test_precision_pooling_zero_variance_limit_is_exact_observation():
    mu_g, mu_l = sp.symbols("mu_g mu_l", real=True)
    var_g, var_l = sp.symbols("var_g var_l", positive=True)
    pooled_var = sp.simplify(var_g * var_l / (var_g + var_l))
    pooled_mu = sp.simplify((mu_g * var_l + mu_l * var_g) / (var_g + var_l))

    assert sp.simplify(sp.limit(pooled_mu, var_l, 0) - mu_l) == 0
    assert sp.simplify(sp.limit(pooled_var, var_l, 0)) == 0
    assert sp.simplify(sp.limit(pooled_mu, var_g, 0) - mu_g) == 0
    assert sp.simplify(sp.limit(pooled_var, var_g, 0)) == 0
