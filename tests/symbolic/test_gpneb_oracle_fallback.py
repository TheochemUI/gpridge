import sympy as sp


def test_oracle_fallback_decreases_quadratic_force_norm():
    lam, r, delta = sp.symbols("lam r delta", positive=True)

    force_norm_sq_before = lam**2 * r**2
    force_norm_sq_after = lam**2 * (r - delta) ** 2
    decrease = sp.factor(force_norm_sq_before - force_norm_sq_after)

    assert decrease == lam**2 * delta * (2 * r - delta)
    assert sp.simplify(decrease.subs(delta, r) - lam**2 * r**2) == 0


def test_oracle_fallback_force_direction_has_correct_sign():
    lam, x, delta = sp.symbols("lam x delta", positive=True)

    force_norm_sq_before = lam**2 * x**2
    force_step_after = lam**2 * (x - delta) ** 2
    gradient_step_after = lam**2 * (x + delta) ** 2

    force_step_decrease = sp.factor(force_norm_sq_before - force_step_after)
    gradient_step_decrease = sp.factor(
        force_norm_sq_before - gradient_step_after
    )

    assert force_step_decrease == lam**2 * delta * (2 * x - delta)
    assert gradient_step_decrease == -lam**2 * delta * (2 * x + delta)


def test_climbing_image_force_variance_is_gradient_variance_trace():
    theta = sp.symbols("theta", real=True)
    s1, s2 = sp.symbols("s1 s2", positive=True)
    tau = sp.Matrix([sp.cos(theta), sp.sin(theta)])
    identity = sp.eye(2)

    # CI force is (-I + 2 tau tau^T) g. For a unit tangent, this is a
    # reflection, so the trace of the force covariance equals the
    # trace of the gradient covariance.
    ci_map = -identity + 2 * tau * tau.T
    grad_cov = sp.diag(s1, s2)
    force_cov = ci_map * grad_cov * ci_map.T

    trace_difference = sp.trigsimp(sp.trace(force_cov) - (s1 + s2))
    assert trace_difference == 0


def test_standard_neb_force_variance_is_bounded_by_gradient_variance_trace():
    theta = sp.symbols("theta", real=True)
    s1, s2 = sp.symbols("s1 s2", positive=True)
    tau = sp.Matrix([sp.cos(theta), sp.sin(theta)])
    identity = sp.eye(2)

    # Perpendicular projection is -(I - tau tau^T) g. Its covariance
    # trace is no larger than the gradient covariance trace for a unit
    # tangent.
    projector = -(identity - tau * tau.T)
    grad_cov = sp.diag(s1, s2)
    force_cov = projector * grad_cov * projector.T

    remaining = sp.trigsimp((s1 + s2) - sp.trace(force_cov))
    expected = s1 * sp.cos(theta) ** 2 + s2 * sp.sin(theta) ** 2
    assert sp.trigsimp(remaining - expected) == 0
