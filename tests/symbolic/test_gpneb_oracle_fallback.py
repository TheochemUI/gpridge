import sympy as sp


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


def test_energy_variance_does_not_certify_force_variance():
    x, xp, ell, sigma2 = sp.symbols("x xp ell sigma2", positive=True)
    k = sigma2 * sp.exp(-((x - xp) ** 2) / (2 * ell**2))

    k_x0 = k.subs(xp, 0)
    k_00 = k.subs({x: 0, xp: 0})

    energy_var = sp.simplify(k_00 - k_00 * k_00 / k_00)

    dvar_prior = sp.diff(k, x, xp).subs({x: 0, xp: 0})
    dcov = sp.diff(k_x0, x).subs(x, 0)
    gradient_var = sp.simplify(dvar_prior - dcov * dcov / k_00)

    assert energy_var == 0
    assert gradient_var == sigma2 / ell**2


def test_force_proportional_fallback_contracts_linear_residual():
    dt, kappa, error = sp.symbols("dt kappa error", positive=True)
    next_error = sp.simplify(error + dt * (-kappa * error))
    assert sp.simplify(next_error - (1 - dt * kappa) * error) == 0
