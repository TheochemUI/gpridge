import sympy as sp


def test_trust_cap_preserves_force_descent_direction():
    h, x, alpha, delta = sp.symbols("h x alpha delta", positive=True)

    force = -h * x
    unbounded_step = alpha * force
    clipped_step = delta * sp.sign(unbounded_step)

    assert sp.simplify(force * clipped_step - delta * h * x) == 0


def test_clipped_quadratic_step_keeps_rayleigh_curvature():
    h, x, alpha, delta = sp.symbols("h x alpha delta", positive=True)

    force = -h * x
    clipped_step = delta * sp.sign(alpha * force)
    force_next = -h * (x + clipped_step)
    y = force - force_next

    assert sp.simplify(clipped_step * y / (clipped_step * clipped_step) - h) == 0
    assert sp.simplify(clipped_step * clipped_step / (clipped_step * y) - 1 / h) == 0
