"""SymPy derivation for an exact SCG curvature oracle.

This file is intentionally offline-only validation. It proves the directional
first and second derivatives of the GP negative log marginal likelihood along
an optimizer search direction without introducing any symbolic runtime
dependency into the C++ library.
"""

import sympy as sp


def _gp_objective(C_t, y):
    return sp.Rational(1, 2) * (sp.log(C_t.det()) + (y.T * C_t.inv() * y)[0, 0])


def _build_directional_problem():
    a, b, c = sp.symbols("a b c", positive=True)
    d11, d12, d22 = sp.symbols("d11 d12 d22")
    e11, e12, e22 = sp.symbols("e11 e12 e22")
    y1, y2 = sp.symbols("y1 y2")
    t = sp.symbols("t")

    C0 = sp.Matrix([[a, b], [b, c]])
    D = sp.Matrix([[d11, d12], [d12, d22]])
    E = sp.Matrix([[e11, e12], [e12, e22]])
    y = sp.Matrix([[y1], [y2]])
    C_t = C0 + t * D + sp.Rational(1, 2) * t**2 * E
    return t, C0, D, E, y, C_t


def test_exact_first_directional_derivative_matches_closed_form():
    """d/dt f(C(t))|_0 equals the solve-based GP directional gradient."""
    t, C0, D, E, y, C_t = _build_directional_problem()
    del E

    A = C0.inv()
    alpha = A * y
    objective = _gp_objective(C_t, y)
    symbolic = sp.simplify(sp.diff(objective, t).subs(t, 0))
    closed = sp.simplify(
        sp.Rational(1, 2) * ((A * D).trace() - (alpha.T * D * alpha)[0, 0])
    )

    assert sp.simplify(symbolic - closed) == 0


def test_exact_second_directional_derivative_matches_closed_form():
    """d²/dt² f(C(t))|_0 gives the exact SCG curvature pᵀHp."""
    t, C0, D, E, y, C_t = _build_directional_problem()

    A = C0.inv()
    alpha = A * y
    objective = _gp_objective(C_t, y)
    symbolic = sp.simplify(sp.diff(objective, t, 2).subs(t, 0))
    closed = sp.simplify(
        sp.Rational(1, 2)
        * (
            -(A * D * A * D).trace()
            + (A * E).trace()
            + 2 * (alpha.T * D * A * D * alpha)[0, 0]
            - (alpha.T * E * alpha)[0, 0]
        )
    )

    assert sp.simplify(symbolic - closed) == 0


def test_zero_second_covariance_reduces_to_gauss_newton_like_term():
    """When d²C[p,p]=0, the exact curvature drops the E terms cleanly."""
    t, C0, D, E, y, C_t = _build_directional_problem()

    objective = _gp_objective(C0 + t * D, y)
    symbolic = sp.simplify(sp.diff(objective, t, 2).subs(t, 0))

    A = C0.inv()
    alpha = A * y
    closed = sp.simplify(
        sp.Rational(1, 2)
        * (-(A * D * A * D).trace() + 2 * (alpha.T * D * A * D * alpha)[0, 0])
    )

    assert sp.simplify(symbolic - closed) == 0


def test_inverse_covariance_first_directional_form_is_equivalent():
    """The exact first directional derivative has an equivalent A=C^{-1} form."""
    t, C0, D, E, y, C_t = _build_directional_problem()
    del E

    A = C0.inv()
    Aprime = -A * D * A
    objective = _gp_objective(C_t, y)
    symbolic = sp.simplify(sp.diff(objective, t).subs(t, 0))
    inverse_form = sp.simplify(
        sp.Rational(1, 2) * (-(C0 * Aprime).trace() + (y.T * Aprime * y)[0, 0])
    )

    assert sp.simplify(symbolic - inverse_form) == 0


def test_inverse_covariance_second_directional_form_is_equivalent():
    """The exact SCG curvature also has an equivalent A=C^{-1} form."""
    t, C0, D, E, y, C_t = _build_directional_problem()

    A = C0.inv()
    Aprime = -A * D * A
    Asecond = 2 * A * D * A * D * A - A * E * A
    objective = _gp_objective(C_t, y)
    symbolic = sp.simplify(sp.diff(objective, t, 2).subs(t, 0))
    inverse_form = sp.simplify(
        sp.Rational(1, 2)
        * (
            (C0 * Aprime * C0 * Aprime).trace()
            - (C0 * Asecond).trace()
            + (y.T * Asecond * y)[0, 0]
        )
    )

    assert sp.simplify(symbolic - inverse_form) == 0


def test_trailing_noise_coordinate_is_log_variance_directional():
    """C++ trailing noise theta is log(sigma_n^2), not log(sigma_n)."""
    theta_noise, direction, t = sp.symbols("theta_noise direction t", real=True)
    sigma2 = sp.exp(theta_noise)
    sigma2_t = sp.exp(theta_noise + t * direction)

    first = sp.diff(sigma2_t, t).subs(t, 0)
    second = sp.diff(sigma2_t, t, 2).subs(t, 0)

    assert sp.simplify(first - sigma2 * direction) == 0
    assert sp.simplify(second - sigma2 * direction**2) == 0


def test_scg_weakly_informative_prior_derivatives():
    """Closed forms used by SCG priors match symbolic differentiation."""
    w, nu, s2, a2 = sp.symbols("w nu s2 a2", positive=True, real=True)
    sigma_m_sq = sp.exp(w)
    half_cauchy = sp.log(1 + sigma_m_sq / a2) - sp.Rational(1, 2) * w

    half_cauchy_grad = sigma_m_sq / (a2 + sigma_m_sq) - sp.Rational(1, 2)
    half_cauchy_curv = a2 * sigma_m_sq / (a2 + sigma_m_sq) ** 2
    assert sp.simplify(sp.diff(half_cauchy, w) - half_cauchy_grad) == 0
    assert sp.simplify(sp.diff(half_cauchy, w, 2) - half_cauchy_curv) == 0

    ell_sq = sp.exp(2 * w)
    student_norm = sp.Rational(1, 2) * (nu + 1)
    half_student = student_norm * sp.log(1 + ell_sq / (nu * s2)) - w
    half_student_grad = 2 * student_norm * ell_sq / (nu * s2 + ell_sq) - 1
    half_student_curv = (
        4 * nu * student_norm * s2 * ell_sq / (nu * s2 + ell_sq) ** 2
    )
    assert sp.simplify(sp.diff(half_student, w) - half_student_grad) == 0
    assert sp.simplify(sp.diff(half_student, w, 2) - half_student_curv) == 0
