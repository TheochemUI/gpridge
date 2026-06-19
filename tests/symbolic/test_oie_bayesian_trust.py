import sympy as sp


def test_oie_bayesian_trust_reject_deficit_is_unit_invariant():
    drift, trust, variance, variance_tol = sp.symbols(
        "drift trust variance variance_tol", positive=True
    )
    s_distance, s_energy = sp.symbols("s_distance s_energy", positive=True)

    drift_deficit = drift / trust
    posterior_deficit = variance / variance_tol
    reject_deficit = sp.Min(drift_deficit, posterior_deficit)

    scaled_reject_deficit = sp.Min(
        (s_distance * drift) / (s_distance * trust),
        (s_energy**2 * variance) / (s_energy**2 * variance_tol),
    )

    assert sp.simplify(scaled_reject_deficit - reject_deficit) == 0


def test_oie_bayesian_trust_rejects_only_when_both_certificates_fail():
    drift, trust, variance, variance_tol = sp.symbols(
        "drift trust variance variance_tol", positive=True
    )

    drift_deficit = drift / trust
    posterior_deficit = variance / variance_tol
    reject_deficit = sp.Min(drift_deficit, posterior_deficit)

    assert sp.simplify(
        reject_deficit.subs(variance, variance_tol) - sp.Min(drift_deficit, 1)
    ) == 0
    assert sp.simplify(
        reject_deficit.subs(drift, trust) - sp.Min(1, posterior_deficit)
    ) == 0
