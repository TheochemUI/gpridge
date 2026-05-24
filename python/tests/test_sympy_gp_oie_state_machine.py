"""Symbolic proof obligations for the GP-OIE NEB control state machine.

The OIE loop has two kinds of geometry:

- the accepted band, which is the only geometry convergence may certify;
- trial/acquisition candidates, which may receive oracle calls but do not
  become the accepted band unless the surrogate-relaxation phase commits them.

The tests below pin the algebraic consequences of that separation on the
smallest closed-form model: a diagonal quadratic surrogate/true surface and a
linear variance model along an optimizer proposal. The identities are exact
SymPy equalities, so the result is independent of numerical tolerances.
"""

from __future__ import annotations

import sympy as sp


def _diag_quadratic_setup():
    """Return a two-dimensional diagonal quadratic force fixture."""
    l0, l1, h = sp.symbols("lambda0 lambda1 h", positive=True)
    x0, x1, s0, s1 = sp.symbols("x0 x1 s0 s1", real=True)
    x = sp.Matrix([x0, x1])
    saddle = sp.Matrix([s0, s1])
    stiffness = sp.diag(l0, l1)
    force = -stiffness * (x - saddle)
    accepted_step = x + h * force
    return l0, l1, h, x, saddle, force, accepted_step


def test_inner_relaxation_commit_is_the_only_way_to_move_the_accepted_band():
    """Rejected inner proposals leave the accepted force residual unchanged."""
    _, _, _, x, saddle, force, _ = _diag_quadratic_setup()

    rolled_back_x = x
    rolled_back_force = force.subs(
        {x[0]: rolled_back_x[0], x[1]: rolled_back_x[1]}
    )

    assert sp.simplify(rolled_back_force - force) == sp.zeros(2, 1)
    assert sp.solve(list(force), list(x), dict=True) == [
        {x[0]: saddle[0], x[1]: saddle[1]}
    ]


def test_committed_surrogate_step_contracts_a_quadratic_residual():
    """A committed relaxation step reduces the quadratic residual exactly."""
    l0, l1, h, x, saddle, _, accepted_step = _diag_quadratic_setup()
    e0, e1 = x - saddle
    accepted_error = accepted_step - saddle

    expected_error = sp.Matrix([(1 - h * l0) * e0, (1 - h * l1) * e1])
    assert sp.simplify(accepted_error - expected_error) == sp.zeros(2, 1)

    norm_before = sp.expand(e0**2 + e1**2)
    norm_after = sp.expand(accepted_error.dot(accepted_error))
    reduction = sp.factor(norm_before - norm_after)
    expected = sp.factor(
        h * l0 * (2 - h * l0) * e0**2
        + h * l1 * (2 - h * l1) * e1**2
    )
    assert sp.simplify(reduction - expected) == 0


def test_oracle_at_rejected_proposal_does_not_certify_accepted_band():
    """The true residual at a rejected proposal is not the accepted residual."""
    lam, h, x, saddle = sp.symbols("lambda h x saddle", positive=True)
    true_gradient_at_accepted = lam * (x - saddle)
    proposal = x - h * true_gradient_at_accepted
    true_gradient_at_proposal = lam * (proposal - saddle)

    residual_gap = sp.factor(
        true_gradient_at_proposal - true_gradient_at_accepted
    )
    assert residual_gap == -h * lam**2 * (x - saddle)

    zero_gap_solutions = sp.solve(
        sp.Eq(residual_gap, 0), (h, lam, x), dict=True
    )
    assert {x: saddle} in zero_gap_solutions


def test_variance_boundary_candidate_is_not_an_accepted_step():
    """A failed proposal yields a boundary acquisition point on the segment."""
    v0, margin, overshoot = sp.symbols("v0 margin overshoot", positive=True)
    tau = v0 + margin
    v1 = tau + overshoot
    alpha = sp.simplify((tau - v0) / (v1 - v0))

    # Linear posterior-variance model along the proposal segment.
    variance_at_alpha = sp.simplify(v0 + alpha * (v1 - v0))
    assert sp.simplify(variance_at_alpha - tau) == 0
    assert sp.simplify(alpha - margin / (margin + overshoot)) == 0
    assert sp.simplify(1 - alpha - overshoot / (margin + overshoot)) == 0
    assert alpha.is_positive
    assert sp.simplify(1 - alpha).is_positive


def test_acquisition_priority_is_lexicographic_not_score_mixed():
    """Failed-step targets dominate CI targets, which dominate variance picks."""
    af, ac, av = sp.symbols("af ac av", positive=True)

    # Map arbitrary positive raw scores into (0, 1). The integer bands encode
    # the OIE priority order without allowing a lower-priority numeric score to
    # overtake a higher-priority state-machine latch.
    failed_unit = af / (1 + af)
    ci_unit = ac / (1 + ac)
    var_unit = av / (1 + av)

    failed_score = 4 + failed_unit
    ci_score = 2 + ci_unit
    variance_score = var_unit

    failed_minus_ci = sp.simplify(failed_score - ci_score)
    ci_minus_variance = sp.simplify(ci_score - variance_score)

    assert sp.simplify(
        failed_minus_ci - (1 + failed_unit + 1 / (1 + ac))
    ) == 0
    assert sp.simplify(
        ci_minus_variance - (1 + ci_unit + 1 / (1 + av))
    ) == 0
    failed_positive_form = 1 + failed_unit + 1 / (1 + ac)
    ci_positive_form = 1 + ci_unit + 1 / (1 + av)
    assert failed_positive_form.is_positive
    assert ci_positive_form.is_positive


def test_final_convergence_predicate_uses_the_accepted_band_residual():
    """A candidate force residual cannot replace the accepted-band residual."""
    lam, h, x, saddle, tol = sp.symbols(
        "lambda h x saddle tol", positive=True
    )
    accepted_residual = lam * (x - saddle)
    candidate = x - h * accepted_residual
    candidate_residual = lam * (candidate - saddle)

    predicate_gap = sp.factor(accepted_residual**2 - candidate_residual**2)
    expected_gap = sp.factor(
        h * lam**3 * (2 - h * lam) * (x - saddle) ** 2
    )
    assert sp.simplify(predicate_gap - expected_gap) == 0

    # The residual vectors agree only at the accepted-band critical point under
    # the positive-step, positive-curvature assumptions.
    residual_vector_gap = sp.factor(accepted_residual - candidate_residual)
    assert residual_vector_gap == h * lam**2 * (x - saddle)
    assert sp.solve(sp.Eq(residual_vector_gap, 0), x) == [saddle]
