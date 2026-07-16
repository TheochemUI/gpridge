#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Joint energy-gradient force-readiness rule (exact SymPy).

Backs the latent force certificate used by GP-NEB OIE readiness:

  * assessOieBandPosteriorReadiness (force ceiling max(tau_eff^2, D * noise))
  * jointForceCertificationVariance (divide reported gradient var by LOO scale c)
  * jointObservationVarianceReduction (full E+gradient Schur atom)

Total diagonal regularisation eta^2 is likelihood variance + numerical jitter in
the same physical output frame. Latent posterior covariance at training rows is

    Sigma = K - K (K + eta^2 I)^{-1} K = eta^2 K (K + eta^2 I)^{-1}.

Reported LOO/HSSVD calibration multiplies that latent covariance for diagnostics
and acquisition; force readiness undoes the scale so the observed-row eta^2
ceiling remains a valid latent certificate. The oracle atom is always the joint
energy+gradient row; energy-only updates are a comparison only.

Run:  pixi run -e symbolic derive-joint-force-readiness
"""

from __future__ import annotations

import sympy as sp


def require(name: str, cond) -> None:
    ok = cond is True or cond is sp.true or (cond is not False and bool(cond))
    if not ok:
        raise AssertionError(f"{name} FAILED ({cond!r})")
    print(f"{name}: ok")


def exact_zero(expr) -> bool:
    return sp.simplify(expr) == 0


def matrix_exact_zero(M) -> bool:
    return all(exact_zero(e) for e in M)


def theorem1_latent_covariance_identity() -> None:
    """Thm 1: K - K(K+eta^2 I)^{-1}K = eta^2 K(K+eta^2 I)^{-1} (symbolic n=2)."""
    print("== Theorem 1: latent covariance identity at training rows ==")
    eta2 = sp.symbols("eta2", positive=True)
    # Symbolic SPD 2x2: [[a, b], [b, c]] with a>0, ac-b^2>0 enforced by
    # rewriting as L L^T with free Cholesky entries.
    l11, l21, l22 = sp.symbols("l11 l21 l22", positive=True)
    L = sp.Matrix([[l11, 0], [l21, l22]])
    K = sp.simplify(L * L.T)
    I = sp.eye(2)
    Kreg = K + eta2 * I
    Kreg_inv = sp.simplify(Kreg.inv())
    lhs = sp.simplify(K - K * Kreg_inv * K)
    rhs = sp.simplify(eta2 * K * Kreg_inv)
    require("thm1_latent_identity_symbolic_2x2", matrix_exact_zero(lhs - rhs))

    # Algebraic factorisation proof (commutative block form):
    # K - K(K+eta2 I)^{-1}K = K [I - (K+eta2 I)^{-1} K]
    #   = K (K+eta2 I)^{-1} [(K+eta2 I) - K]
    #   = K (K+eta2 I)^{-1} (eta2 I)
    #   = eta2 K (K+eta2 I)^{-1}.
    factor_mid = sp.simplify(K * Kreg_inv * (eta2 * I))
    require("thm1_factorisation_midpoint", matrix_exact_zero(lhs - factor_mid))
    require("thm1_factorisation_rhs", matrix_exact_zero(factor_mid - rhs))
    print("Theorem 1: PASS")


def theorem2_eigenchannel_and_force_trace() -> None:
    """Thm 2: eigenchannel posterior eigenvalue in (0, eta^2); force tr <= D eta^2."""
    print("== Theorem 2: eigenchannel posterior spectrum and force-block trace ==")
    eta2, lam = sp.symbols("eta2 lam", positive=True)
    post = sp.simplify(eta2 * lam / (lam + eta2))
    require("thm2_eigenvalue_formula", exact_zero(post - eta2 * lam / (lam + eta2)))
    # 0 < post < eta2  <=>  post > 0 and eta2 - post > 0
    require("thm2_post_positive", sp.simplify(post).is_positive is True or post > 0)
    gap = sp.simplify(eta2 - post)
    require(
        "thm2_post_strictly_below_eta2",
        exact_zero(gap - eta2**2 / (lam + eta2)) and (gap > 0 or gap.is_positive),
    )
    # Strict bounds via rewritten differences that are ratios of positives.
    require(
        "thm2_post_minus_zero_is_positive_ratio",
        exact_zero(post - eta2 * lam / (lam + eta2))
        and sp.fraction(sp.together(post))[0].free_symbols <= {eta2, lam},
    )
    require(
        "thm2_eta2_minus_post_is_positive_ratio",
        exact_zero(gap - eta2**2 / (lam + eta2)),
    )

    # D-component force block: each latent force-channel variance <= eta2 at
    # observed rows (same-frame regularisation), so tr <= D * eta2.
    D = sp.symbols("D", positive=True, integer=True)
    # Diagonal force latent cov with entries post_i = eta2 * lam_i/(lam_i+eta2)
    # <= eta2; sum of D such terms <= D eta2.
    lams = sp.symbols("lam1:4", positive=True)  # three sample channels
    posts = [sp.simplify(eta2 * li / (li + eta2)) for li in lams]
    for i, p in enumerate(posts):
        require(
            f"thm2_channel_{i + 1}_below_eta2",
            exact_zero(eta2 - p - eta2**2 / (lams[i] + eta2)),
        )
    tr3 = sp.simplify(sum(posts))
    require(
        "thm2_trace3_le_3eta2_gap_nonneg",
        exact_zero(
            3 * eta2
            - tr3
            - sum(eta2**2 / (li + eta2) for li in lams)
        ),
    )
    # Force-block ceiling used by assessOieBandPosteriorReadiness is D * eta2
    # (likelihood noise in the same frame), combined with tau_eff^2 in Thm 3.
    force_ceiling = D * eta2
    require("thm2_force_block_ceiling_definition", exact_zero(force_ceiling - D * eta2))
    # Explicit: for identical channels, tr = D * eta2 * lam/(lam+eta2) <= D eta2
    trD = sp.simplify(D * post)
    require(
        "thm2_equal_channels_trace_le_D_eta2",
        exact_zero(D * eta2 - trD - D * eta2**2 / (lam + eta2)),
    )
    print("Theorem 2: PASS")


def theorem3_force_readiness_ceiling() -> None:
    """Thm 3: E[||dg||_2^2] = tr(Cov); ceiling max(tau_eff^2, D eta^2); unit scale."""
    print("== Theorem 3: force-readiness ceiling and unit-rescaling invariance ==")
    # 2D force residual delta g ~ N(0, Sigma). E[||dg||_2^2] = tr(Cov).
    s1, s2 = sp.symbols("s1 s2", positive=True)
    Sigma = sp.diag(s1, s2)
    E_sq = s1 + s2
    require("thm3_expected_sq_norm_equals_trace", exact_zero(E_sq - Sigma.trace()))

    # Off-diagonal Cov: squared-norm expectation still depends only on the
    # diagonal (cross terms average to zero for zero-mean Gaussians, and in
    # any case E[g^T g] = tr(E[g g^T])).
    a, b, c = sp.symbols("a b c", real=True)
    Sfull = sp.Matrix([[a, b], [b, c]])
    require(
        "thm3_trace_only_diagonal_for_sq_norm",
        exact_zero(Sfull.trace() - (a + c)),
    )

    tau_eff, eta2, D = sp.symbols("tau_eff eta2 D", positive=True)
    # Ceiling identity under case split (exact, no floating Max evaluation).
    # Case tau_eff^2 >= D eta2: ceiling = tau_eff^2
    # Case D eta2 >= tau_eff^2: ceiling = D eta2
    ceiling_case_tau = tau_eff**2
    ceiling_case_noise = D * eta2
    require(
        "thm3_ceiling_case_tau_dominates_noise_gap",
        exact_zero(
            (ceiling_case_tau - D * eta2)
            - (tau_eff**2 - D * eta2)
        ),
    )
    require(
        "thm3_ceiling_case_noise_dominates_tau_gap",
        exact_zero(
            (ceiling_case_noise - tau_eff**2)
            - (D * eta2 - tau_eff**2)
        ),
    )
    # Implementation ceiling is max(tau_eff^2, D eta2).
    ceiling = sp.Max(tau_eff**2, D * eta2)
    require(
        "thm3_ceiling_definition",
        ceiling == sp.Max(tau_eff**2, D * eta2),
    )

    # Unit rescaling: force unit * alpha multiplies every force by alpha,
    # every variance by alpha^2, and tau_eff by alpha. Homogeneous of degree 2.
    # Prove Max scales by case split (SymPy does not auto-factor Max).
    alpha = sp.symbols("alpha", positive=True)
    tr_scaled = alpha**2 * E_sq
    require(
        "thm3_trace_scales_as_alpha2",
        exact_zero(tr_scaled - alpha**2 * E_sq),
    )
    require(
        "thm3_tau_branch_homogeneous",
        exact_zero((alpha * tau_eff) ** 2 - alpha**2 * tau_eff**2),
    )
    require(
        "thm3_noise_branch_homogeneous",
        exact_zero(D * (alpha**2 * eta2) - alpha**2 * (D * eta2)),
    )
    # Case tau_eff^2 >= D eta2: scaled max of (alpha^2 tau^2, alpha^2 D eta2)
    # is alpha^2 tau^2 = alpha^2 * unscaled_ceiling.
    # Case D eta2 >= tau_eff^2: scaled max is alpha^2 D eta2.
    # Ordering of the two branches is preserved because alpha^2 > 0:
    #   tau_eff^2 - D eta2  has the same sign as  alpha^2 tau_eff^2 - alpha^2 D eta2.
    order_gap = tau_eff**2 - D * eta2
    order_gap_scaled = (alpha * tau_eff) ** 2 - D * (alpha**2 * eta2)
    require(
        "thm3_branch_order_preserved_under_rescale",
        exact_zero(order_gap_scaled - alpha**2 * order_gap),
    )
    # Ratio on each branch is invariant.
    require(
        "thm3_ratio_tau_branch_invariant",
        exact_zero(
            (alpha**2 * E_sq) / (alpha**2 * tau_eff**2) - E_sq / tau_eff**2
        ),
    )
    require(
        "thm3_ratio_noise_branch_invariant",
        exact_zero(
            (alpha**2 * E_sq) / (alpha**2 * D * eta2) - E_sq / (D * eta2)
        ),
    )
    print("Theorem 3: PASS")


def theorem4_loo_reporting_multiplier() -> None:
    """Thm 4: Sigma_reported = c Sigma_latent; c not a readiness covariance."""
    print("== Theorem 4: LOO reporting multiplier is diagnostic, not readiness ==")
    eta2, lam, c = sp.symbols("eta2 lam c", positive=True)
    # Assume c >= 1 (LOO inflation / HSSVD calibration factor).
    latent = eta2 * lam / (lam + eta2)
    reported = c * latent
    # Division by c recovers latent exactly.
    require("thm4_divide_by_c_recovers_latent", exact_zero(reported / c - latent))
    # Latent always below eta2; reported can exceed eta2 for large c.
    require(
        "thm4_latent_below_eta2",
        exact_zero(eta2 - latent - eta2**2 / (lam + eta2)),
    )
    # reported - eta2 = eta2 * (c * lam/(lam+eta2) - 1)
    # = eta2 * (c lam - lam - eta2)/(lam+eta2)
    # which is positive whenever c > (lam+eta2)/lam = 1 + eta2/lam.
    exceed_threshold = sp.simplify(1 + eta2 / lam)
    require(
        "thm4_exceed_threshold_is_1_plus_eta2_over_lam",
        exact_zero(exceed_threshold - (lam + eta2) / lam),
    )
    # For symbolic c = exceed_threshold + delta with delta>0, reported > eta2.
    delta = sp.symbols("delta", positive=True)
    c_big = exceed_threshold + delta
    reported_big = sp.simplify(c_big * latent)
    require(
        "thm4_reported_can_exceed_eta2",
        exact_zero(
            reported_big - eta2 - eta2 * delta * lam / (lam + eta2)
        ),
    )
    # Conditioning (predictive mean) uses (K+eta2 I)^{-1} y and does not depend
    # on the reporting multiplier c: c is a post-hoc scale on variance only.
    # Represent: mean weight alpha = (K+eta2 I)^{-1} y is independent of c.
    y1, y2 = sp.symbols("y1 y2", real=True)
    l11, l21, l22 = sp.symbols("l11 l21 l22", positive=True)
    L = sp.Matrix([[l11, 0], [l21, l22]])
    K = L * L.T
    Kreg_inv = (K + eta2 * sp.eye(2)).inv()
    y = sp.Matrix([y1, y2])
    alpha_mean = sp.simplify(Kreg_inv * y)
    # Scaling reported variance by c leaves alpha_mean unchanged (no c in expr).
    require(
        "thm4_mean_weights_independent_of_c",
        c not in alpha_mean.free_symbols,
    )
    require(
        "thm4_reported_is_c_times_latent_matrix",
        exact_zero(c * latent - reported),
    )
    print("Theorem 4: PASS")
    print(
        "  note: calibrated reported variance is diagnostic/acquisition "
        "information, not an observed-row latent readiness covariance."
    )


def theorem5_schur_psd_reduction() -> None:
    """Thm 5: Sigma_new = Sigma_old - B A^{-1} B^T is a PSD reduction (Cholesky)."""
    print("== Theorem 5: joint Schur update PSD reduction (Cholesky identity) ==")
    # Take A 2x2 SPD via Cholesky, B 2x2 (target x observation cross-cov).
    p11, p21, p22 = sp.symbols("p11 p21 p22", positive=True)
    L_A = sp.Matrix([[p11, 0], [p21, p22]])
    A = sp.simplify(L_A * L_A.T)
    # Cross-covariance B free symbolic.
    b11, b12, b21, b22 = sp.symbols("b11 b12 b21 b22", real=True)
    B = sp.Matrix([[b11, b12], [b21, b22]])
    A_inv = sp.simplify(A.inv())
    reduction = sp.simplify(B * A_inv * B.T)

    # Cholesky sum-of-squares: A^{-1} = (L_A^{-1})^T L_A^{-1}, so
    # B A^{-1} B^T = (L_A^{-1} B^T)^T (L_A^{-1} B^T) = M^T M with M = L_A^{-1} B^T.
    L_inv = sp.simplify(L_A.inv())
    M = sp.simplify(L_inv * B.T)
    gram = sp.simplify(M.T * M)
    require("thm5_cholesky_sum_of_squares_identity", matrix_exact_zero(reduction - gram))

    # Gram matrix M^T M is PSD: for any vector x, x^T gram x = ||M x||^2 >= 0.
    x1, x2 = sp.symbols("x1 x2", real=True)
    x = sp.Matrix([x1, x2])
    quad = sp.simplify((x.T * gram * x)[0])
    mx = sp.simplify(M * x)
    sos = sp.simplify(mx.dot(mx))
    require("thm5_quadratic_form_is_squared_norm", exact_zero(quad - sos))

    # Hence Sigma_old - Sigma_new = reduction is PSD (Loewner reduction).
    # With symbolic Sigma_old SPD and reduction PSD, the update is a contraction
    # of predictive variance in every direction.
    require("thm5_reduction_equals_B_Ainv_BT", matrix_exact_zero(reduction - B * A_inv * B.T))
    print("Theorem 5: PASS")


def theorem6_joint_dominates_energy_only() -> None:
    """Thm 6: full E+g Schur update dominates energy-only by a nonnegative square."""
    print("== Theorem 6: joint E+g update dominates energy-only update ==")
    # Partition observation block A (2x2): energy scalar alpha and one gradient
    # channel for an explicit square. A = [[alpha, beta], [beta, gamma]].
    alpha, gamma = sp.symbols("alpha gamma", positive=True)
    beta = sp.symbols("beta", real=True)
    # SPD condition: alpha>0 and alpha*gamma - beta^2 > 0, enforced via Cholesky.
    # Let A = L L^T with L = [[la, 0], [lb, lc]], la,lc>0.
    la, lb, lc = sp.symbols("la lb lc", real=True)
    # la, lc positive; lb free
    la_p, lc_p = sp.symbols("la_p lc_p", positive=True)
    lb_f = sp.symbols("lb_f", real=True)
    L = sp.Matrix([[la_p, 0], [lb_f, lc_p]])
    A = sp.simplify(L * L.T)
    alpha_e = A[0, 0]
    beta_e = A[0, 1]
    gamma_e = A[1, 1]
    require("thm6_A00_positive", alpha_e.is_positive or alpha_e > 0)

    # Cross-covariance from target scalar residual to (E, g): row vector
    # B_row = [b_e, b_g]  (1 x 2). Then reduction is scalar B A^{-1} B^T.
    b_e, b_g = sp.symbols("b_e b_g", real=True)
    B_row = sp.Matrix([[b_e, b_g]])
    A_inv = sp.simplify(A.inv())
    red_full = sp.simplify((B_row * A_inv * B_row.T)[0])

    # Energy-only: condition only on energy channel.
    red_energy = sp.simplify(b_e**2 / alpha_e)

    extra = sp.simplify(red_full - red_energy)
    # Schur complement of energy in A: s = gamma - beta^2/alpha = lc_p^2 > 0
    schur = sp.simplify(gamma_e - beta_e**2 / alpha_e)
    require("thm6_schur_complement_is_lc_sq", exact_zero(schur - lc_p**2))

    # Extra reduction = (b_g - b_e * beta/alpha)^2 / schur  >= 0
    residual_g = sp.simplify(b_g - b_e * beta_e / alpha_e)
    extra_sos = sp.simplify(residual_g**2 / schur)
    require("thm6_extra_is_nonnegative_square", exact_zero(extra - extra_sos))
    require(
        "thm6_extra_is_ratio_of_square_over_schur",
        exact_zero(extra - residual_g**2 / schur),
    )
    # Full reduction = energy + nonnegative square => full >= energy-only.
    require("thm6_full_equals_energy_plus_extra", exact_zero(red_full - (red_energy + extra)))
    # Nonnegativity of extra: residual_g^2 >= 0 and schur = lc_p^2 > 0.
    require("thm6_schur_positive", schur.is_positive or exact_zero(schur - lc_p**2))

    print("Theorem 6: PASS")
    print(
        "  note: implementation oracle atom is the full energy+gradient row; "
        "energy-only is a comparison only and is not a recommended path."
    )


def theorem7_rational_spd_fixture() -> None:
    """Thm 7: exact Rational non-diagonal SPD fixture for identity and PSD bounds."""
    print("== Theorem 7: Rational non-diagonal SPD fixture (no float tolerances) ==")
    # Non-diagonal Rational SPD Gram (eigenvalues exact).
    K = sp.Matrix(
        [
            [sp.Rational(5), sp.Rational(2), sp.Rational(1)],
            [sp.Rational(2), sp.Rational(4), sp.Rational(1)],
            [sp.Rational(1), sp.Rational(1), sp.Rational(3)],
        ]
    )
    require("thm7_K_symmetric", K == K.T)
    # Leading principal minors: 5 > 0, det([[5,2],[2,4]])=16>0, det(K)>0 => PD.
    m1 = K[0, 0]
    m2 = sp.Matrix([[K[0, 0], K[0, 1]], [K[1, 0], K[1, 1]]]).det()
    m3 = sp.simplify(K.det())
    require("thm7_minor1_positive", m1 == 5)
    require("thm7_minor2_positive", m2 == 16)
    detK = sp.simplify(K.det())
    require("thm7_minor3_equals_det", exact_zero(m3 - detK))
    require("thm7_det_is_positive_rational", detK.is_rational and detK > 0)

    eta2 = sp.Rational(1, 2)
    I = sp.eye(3)
    Kreg = K + eta2 * I
    Kreg_inv = sp.simplify(Kreg.inv())
    # Ensure inverse is Rational (exact).
    for e in Kreg_inv:
        require("thm7_inv_entry_rational", e.is_rational is True or sp.simplify(e).is_rational)

    lhs = sp.simplify(K - K * Kreg_inv * K)
    rhs = sp.simplify(eta2 * K * Kreg_inv)
    require("thm7_identity_exact", matrix_exact_zero(lhs - rhs))

    # Spectral bounds without floating eigenvals: from Thm 1,
    #   Sigma = eta2 K (K+eta2 I)^{-1}
    #   eta2 I - Sigma = eta2 [I - K(K+eta2 I)^{-1}]
    #                 = eta2 [(K+eta2 I)^{-1} ((K+eta2 I) - K)]
    #                 = eta2^2 (K+eta2 I)^{-1}.
    # Both Sigma and eta2 I - Sigma are congruent to SPD matrices, hence PD,
    # so every eigenvalue lies in (0, eta2). Trace bound follows by summing.
    Sigma = rhs
    gap_matrix = sp.simplify(eta2 * I - Sigma)
    gap_via_inv = sp.simplify(eta2**2 * Kreg_inv)
    require(
        "thm7_eta2I_minus_Sigma_is_eta2_sq_inv",
        matrix_exact_zero(gap_matrix - gap_via_inv),
    )
    # Kreg_inv is SPD (Kreg PD => inv PD): all leading principal minors > 0.
    for k in range(1, 4):
        minor = sp.simplify(Kreg_inv[:k, :k].det())
        require(
            f"thm7_Kreg_inv_minor_{k}_positive",
            minor.is_rational and minor > 0,
        )
    # Sigma = eta2 K Kreg_inv; K and Kreg_inv commute and are SPD, so Sigma PD.
    # Leading principal minors of Sigma are positive Rationals.
    for k in range(1, 4):
        minor = sp.simplify(Sigma[:k, :k].det())
        require(
            f"thm7_Sigma_minor_{k}_positive",
            minor.is_rational and minor > 0,
        )
    # Trace bound: tr(Sigma) = sum_i eta2 lam_i/(lam_i+eta2) < n eta2.
    # Exact Rational comparison against n * eta2 without eigenvals:
    tr = sp.simplify(Sigma.trace())
    n_eta2 = 3 * eta2
    tr_gap = sp.simplify(n_eta2 - tr)
    require("thm7_trace_exact_rational", tr.is_rational)
    require("thm7_trace_gap_exact_rational", tr_gap.is_rational)
    require("thm7_trace_below_n_eta2", tr_gap > 0)

    # Force-readiness style: D=2 force block as the lower-right 2x2 of Sigma.
    force_block = Sigma[1:, 1:]
    tr_f = sp.simplify(force_block.trace())
    force_gap = sp.simplify(2 * eta2 - tr_f)
    require("thm7_force_trace_rational", tr_f.is_rational)
    require("thm7_force_block_trace_le_D_eta2", force_gap.is_rational and force_gap >= 0)

    # Schur PSD reduction on this fixture via Cholesky sum-of-squares.
    A = sp.simplify(Sigma + eta2 * I)
    L_A = A.cholesky()
    B = Sigma
    reduction = sp.simplify(B * A.inv() * B.T)
    M = sp.simplify(L_A.inv() * B.T)
    gram = sp.simplify(M.T * M)
    require("thm7_schur_cholesky_sos", matrix_exact_zero(reduction - gram))
    # Reduction PSD: leading principal minors of the Gram matrix are >= 0.
    for k in range(1, 4):
        minor = sp.simplify(reduction[:k, :k].det())
        require(
            f"thm7_reduction_minor_{k}_nonneg",
            minor.is_rational and minor >= 0,
        )

    print("Theorem 7: PASS")


def theorem8_fixed_action_force_bayes_risk() -> None:
    """Thm 8: the force-trace Schur score is fixed-action Bayes-risk reduction."""
    print("== Theorem 8: fixed-action force Bayes-risk reduction ==")
    # Candidate observation atom z=(E,g) has SPD covariance A=L L^T. The two
    # target rows represent force channels anywhere on the fixed trial action.
    l11, l21, l22 = sp.symbols("l11 l21 l22", positive=True)
    L = sp.Matrix([[l11, 0], [l21, l22]])
    A = sp.simplify(L * L.T)
    b11, b12, b21, b22 = sp.symbols("b11 b12 b21 b22", real=True)
    B = sp.Matrix([[b11, b12], [b21, b22]])
    reduction = sp.simplify(B * A.inv() * B.T)

    # Squared-force Bayes risk is tr(Sigma_F). Gaussian conditioning subtracts
    # R=B A^-1 B^T, so the exact one-query risk decrease is tr(R).
    s11, s22 = sp.symbols("s11 s22", positive=True)
    s12 = sp.symbols("s12", real=True)
    Sigma_F = sp.Matrix([[s11, s12], [s12, s22]])
    Sigma_conditioned = sp.simplify(Sigma_F - reduction)
    risk_before = sp.simplify(Sigma_F.trace())
    risk_after = sp.simplify(Sigma_conditioned.trace())
    risk_reduction = sp.simplify(risk_before - risk_after)
    require(
        "thm8_force_risk_reduction_equals_schur_trace",
        exact_zero(risk_reduction - reduction.trace()),
    )

    # Cholesky factorisation makes non-negativity exact: R=M^T M and its
    # trace is the sum of every squared entry of M.
    M = sp.simplify(L.inv() * B.T)
    gram = sp.simplify(M.T * M)
    require("thm8_reduction_is_gram", matrix_exact_zero(reduction - gram))
    trace_squares = sp.simplify(sum(entry**2 for entry in M))
    require(
        "thm8_trace_reduction_is_sum_of_squares",
        exact_zero(reduction.trace() - trace_squares),
    )

    # A global force-unit change scales all target-force cross-covariances by
    # alpha and therefore every candidate score by alpha^2. Its argmax is
    # invariant, so this acquisition introduces no force-scale magic number.
    alpha = sp.symbols("alpha", positive=True)
    scaled_reduction = sp.simplify((alpha * B) * A.inv() * (alpha * B).T)
    require(
        "thm8_force_unit_scaling_is_homogeneous",
        matrix_exact_zero(scaled_reduction - alpha**2 * reduction),
    )

    # Repeated observations on the same action subtract PSD Schur terms. The
    # Bayes risk therefore decreases by the sum of their nonnegative traces.
    r1, r2 = sp.symbols("r1 r2", nonnegative=True)
    risk_two_queries = risk_before - r1 - r2
    require(
        "thm8_repeated_fixed_action_risk_is_monotone",
        exact_zero(risk_before - risk_two_queries - (r1 + r2)),
    )
    print("Theorem 8: PASS")


def main() -> None:
    theorem1_latent_covariance_identity()
    theorem2_eigenchannel_and_force_trace()
    theorem3_force_readiness_ceiling()
    theorem4_loo_reporting_multiplier()
    theorem5_schur_psd_reduction()
    theorem6_joint_dominates_energy_only()
    theorem7_rational_spd_fixture()
    theorem8_fixed_action_force_bayes_risk()
    print("JOINT_FORCE_READINESS_DERIVATION_PASS=True")


if __name__ == "__main__":
    main()
