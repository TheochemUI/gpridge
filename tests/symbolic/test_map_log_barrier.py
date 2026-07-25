import sympy as sp


def test_map_log_barrier_derivatives_are_exact():
    theta, bound, lower, mu, p = sp.symbols("theta bound lower mu p", positive=True)
    upper_gap = bound - theta
    upper_barrier = -mu * sp.log(upper_gap)

    assert sp.simplify(sp.diff(upper_barrier, theta) - mu / upper_gap) == 0
    assert sp.simplify(sp.diff(upper_barrier, theta, 2) - mu / upper_gap**2) == 0
    assert (
        sp.simplify(
            p**2 * sp.diff(upper_barrier, theta, 2) - mu * (-p) ** 2 / upper_gap**2
        )
        == 0
    )

    lower_gap = theta - lower
    lower_barrier = -mu * sp.log(lower_gap)
    assert sp.simplify(sp.diff(lower_barrier, theta) + mu / lower_gap) == 0
    assert sp.simplify(sp.diff(lower_barrier, theta, 2) - mu / lower_gap**2) == 0
    assert (
        sp.simplify(p**2 * sp.diff(lower_barrier, theta, 2) - mu * p**2 / lower_gap**2)
        == 0
    )


def test_map_log_barrier_domain_is_strictly_positive_gap():
    theta, bound = sp.symbols("theta bound", real=True)
    gap = bound - theta

    assert sp.ask(sp.Q.positive(gap), sp.Q.gt(bound, theta)) is True
    assert sp.ask(sp.Q.positive(gap), sp.Q.gt(theta, bound)) is False
