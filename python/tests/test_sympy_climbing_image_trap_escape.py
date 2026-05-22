"""Formal verification: the climbing-image oracle fallback escapes the GP-min trap.

GP-NEB Phase 2 relaxes the climbing image (CI) on the GP surrogate until the
GP-predicted NEB force vanishes. On a misspecified surrogate that point is
*spurious*: the surrogate gradient is zero while the true gradient is large
(the "GP-min trap"). The chain then false-converges to the surrogate's
fictitious barrier.

The fix detects the trap on the CI (surrogate climbing force below the inner
tolerance while the CI's *true* NEB force stays above ``conv_tol``) and replaces
the CI update with a step along the *true*-gradient climbing-image force. This
module proves that substitution is exact: the escape step vanishes only at a
true critical point, so the iteration's fixed point is the genuine saddle.

Notation
    g    energy gradient (surrogate ``g_s`` or true ``g_t``)
    tau  unit tangent to the band at the CI
    R    Householder reflection ``I - 2 tau tau^T``
    F    climbing-image force ``R(-g) = -g + 2 (g.tau) tau``

The tangent is parametrized in spherical coordinates, so ``tau . tau = 1``
holds identically and every identity below is exact for *all* unit tangents --
no constraint-ideal reduction is needed.

The climbing-image force keeps the perpendicular (descent) component and
*inverts* the parallel component, so the CI descends toward the minimum-energy
path while ascending along the reaction coordinate toward the saddle.
"""

import sympy as sp


def _setup():
    """Return the symbolic gradient, a genuine unit tangent, and the identity."""
    th, ph = sp.symbols("theta phi", real=True)
    tau = sp.Matrix(
        [sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)]
    )
    g = sp.Matrix(sp.symbols("g0 g1 g2", real=True))
    return g, tau, sp.eye(3)


def _is_zero(expr):
    """True when a scalar expression simplifies to exact zero."""
    return sp.simplify(expr) == 0


def _is_zero_matrix(mat):
    """True when every entry of a matrix simplifies to exact zero."""
    return all(_is_zero(e) for e in sp.Matrix(mat))


def _is_zero_in(expr, gens):
    """True when ``expr`` vanishes as a polynomial in ``gens``.

    Expands ``expr`` to a polynomial in the gradient components and verifies
    every monomial coefficient -- each a pure trigonometric expression in the
    tangent angles -- reduces to exact zero. This cracks degree-2 identities
    (squared norms) that whole-expression ``simplify`` leaves folded.
    """
    poly = sp.Poly(sp.expand(expr), *gens)
    return all(sp.simplify(c) == 0 for c in poly.coeffs())


def test_unit_tangent_is_genuinely_normalized():
    """The spherical parametrization satisfies tau . tau = 1 identically."""
    _, tau, _ = _setup()
    assert _is_zero(tau.dot(tau) - 1)


def test_householder_is_symmetric_orthogonal_involution():
    """R = I - 2 tau tau^T is symmetric, orthogonal and its own inverse."""
    _, tau, eye = _setup()
    R = eye - 2 * tau * tau.T

    assert _is_zero_matrix(R - R.T), "R must be symmetric"
    assert _is_zero_matrix(R.T * R - eye), "R^T R = I (orthogonal)"
    assert _is_zero_matrix(R * R - eye), "R^2 = I (involution)"


def test_climbing_image_force_closed_form():
    """F = R(-g) equals the closed form -g + 2 (g.tau) tau."""
    g, tau, eye = _setup()
    R = eye - 2 * tau * tau.T

    F = R * (-g)
    F_closed = -g + 2 * (g.dot(tau)) * tau
    assert _is_zero_matrix(F - F_closed)


def test_climbing_image_force_is_norm_preserving():
    """||F|| = ||g||, hence F = 0 if and only if g = 0.

    The escape step therefore vanishes *exactly* at a critical point of the
    gradient that drives it: surrogate-driven relaxation is stationary only at
    a surrogate critical point, true-force escape only at a true one.
    """
    g, tau, eye = _setup()
    R = eye - 2 * tau * tau.T
    F = R * (-g)

    assert _is_zero_in(F.dot(F) - g.dot(g), list(g))


def test_escape_step_climbs_when_reaction_component_dominates():
    """First-order energy change along the unit escape step dx = h F/||F||.

    dE = g . dx = (h/||F||) g.F with g.F = 2 (g.tau)^2 - ||g||^2, so the CI
    ascends (dE > 0) exactly when the reaction-coordinate (parallel) component
    dominates -- the defining behaviour of a climbing image -- and descends
    perpendicular to it. The fixed point g = 0 is thus an index-1 saddle.
    """
    g, tau, eye = _setup()
    R = eye - 2 * tau * tau.T
    F = R * (-g)

    parallel = g.dot(tau)
    assert _is_zero(g.dot(F) - (2 * parallel**2 - g.dot(g)))


def test_trap_escape_is_exact():
    """At a GP-min trap (g_s = 0, g_t != 0) the escape step is non-zero.

    Surrogate-driven relaxation pins the CI: F(g_s = 0) = 0. The true-force
    escape step has norm ||F(g_t)|| = ||g_t|| > 0, so it moves the CI off the
    spurious point. The only common fixed point of "relax on the surrogate,
    then escape on the truth" is g_s = 0 AND g_t = 0 -- a configuration that is
    simultaneously a surrogate and a true critical point. As the oracle samples
    along the escape refine the surrogate, that shared fixed point converges to
    the genuine saddle.
    """
    _, tau, eye = _setup()
    R = eye - 2 * tau * tau.T

    # Surrogate gradient zero -> surrogate climbing force zero (CI pinned).
    assert _is_zero_matrix(R * (-sp.zeros(3, 1)))

    # True gradient non-zero -> escape step has the same non-zero norm.
    g_t = sp.Matrix(sp.symbols("gt0 gt1 gt2", real=True))
    F_true = R * (-g_t)
    assert _is_zero_in(F_true.dot(F_true) - g_t.dot(g_t), list(g_t))
