import sympy as sp


def test_diagonal_imspe_gain_is_variance_monotone():
    v, sigma_n_sq = sp.symbols("v sigma_n_sq", positive=True)
    drift_label = sp.symbols("drift_label")
    gain = v**2 / (v + sigma_n_sq)
    posterior_risk_utility = gain
    gradient = sp.diff(gain, v)

    assert (
        sp.factor(
            sp.together(
                gradient - (v * (v + 2 * sigma_n_sq)) / (v + sigma_n_sq) ** 2
            )
        )
        == 0
    )
    assert sp.factor(sp.together(gradient)).is_positive
    assert sp.simplify(gain.subs(sigma_n_sq, 0) - v) == 0
    assert sp.diff(posterior_risk_utility, drift_label) == 0


def test_neutral_mean_expected_improvement_is_variance_monotone():
    sigma = sp.symbols("sigma", positive=True)
    z = sp.Integer(0)
    phi_at_zero = sp.exp(-z**2 / 2) / sp.sqrt(2 * sp.pi)
    neutral_ei = sigma * phi_at_zero

    assert sp.simplify(neutral_ei - sigma / sp.sqrt(2 * sp.pi)) == 0
    assert sp.diff(neutral_ei, sigma).is_positive
