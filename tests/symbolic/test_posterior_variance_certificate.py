import sympy as sp


def test_zero_variance_is_exact_observation_certificate():
    mu_g, mu_l = sp.symbols("mu_g mu_l", real=True)
    var_g, var_l = sp.symbols("var_g var_l", positive=True)

    pooled_var = sp.simplify(var_g * var_l / (var_g + var_l))
    pooled_mu = sp.simplify((mu_g * var_l + mu_l * var_g) / (var_g + var_l))

    assert sp.simplify(sp.limit(pooled_var, var_l, 0)) == 0
    assert sp.simplify(sp.limit(pooled_mu, var_l, 0) - mu_l) == 0


def test_posterior_variance_certificate_is_closed_and_scale_free():
    variance, threshold = sp.symbols("variance threshold", nonnegative=True)
    scale, eps = sp.symbols("scale eps", positive=True)

    normalized_deficit = variance / threshold
    scaled_deficit = (scale**2 * variance) / (scale**2 * threshold)

    assert sp.simplify(scaled_deficit - normalized_deficit) == 0
    assert sp.simplify(normalized_deficit.subs(variance, 0)) == 0
    assert sp.simplify(normalized_deficit.subs(variance, threshold) - 1) == 0
    assert (
        sp.simplify(
            normalized_deficit.subs(variance, threshold * (1 + eps)) - (1 + eps)
        )
        == 0
    )
