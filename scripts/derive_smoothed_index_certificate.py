# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13,<2"]
# ///
"""The saddle index certificate as a Max-and-Smooth posterior.

Hrafnkelsson, Siegert, Huser, Bakka and Johannesson (Bayesian Analysis
16, 611, 2021, doi:10.1214/20-BA1219) approximate a latent Gaussian model
in two steps: Max replaces the likelihood by a Gaussian at the maximum
likelihood estimate with the observed information as its precision, and
Smooth fits the Gaussian-Gaussian model that is left, whose posterior is
closed form and whose hyperparameters follow from a marginal that needs
no further integration.

The dimer's index certificate is that model. The latent field is the
Hessian H at the midpoint; its prior is the surrogate's Hessian H0 = V
diag(lambda) V^T with the error E = sum_k e_k v_k v_k^T + C: an error
e_k on each surrogate eigenvalue, of variance v_abs + v_rel lambda_k^2,
and a coupling matrix C of independent entries of variance v_cpl (half
off the diagonal). Independent entry errors of one common variance
were tried first and are wrong at this size: a block of twenty
unmeasured stiff modes with entry errors of one eV/A^2 samples a
lowest eigenvalue of minus fourteen (the random-matrix edge), so the
loop measured twenty-six of thirty-three columns on c5ht. Surrogate
Hessian errors are structured, mostly eigenvalue errors with small
rotations; only the couplings build a bulk, at their own fitted scale.
The product of measured entry marginals supplies initial variance scales
(coordinate ascent, each coordinate bracketed as in item 4). The fit
then maximizes the joint measured-entry likelihood, which includes the
cross-entry covariance of the eigenvalue errors. A marginal fit alone
can assign zero coupling variance to an incompatible measured contrast.
The data are measured Hessian columns: a central difference along the
unit direction u is the maximum likelihood estimate of H u, and the
stencil's truncation estimate supplies the observation variance, whose
inverse is its information tau. Smooth conditions the joint prior on the
columns, retaining the correlations induced by shared eigenvalue errors.
The exact joint conditioning and its latent reduction are checked in
derive_structured_hessian_conditioning.py. The scalar checks here apply
to the coupling component and the marginal terms, not the full posterior.

Checked here:
  1. the isotropic coupling component is rotation invariant:
     Var(w^T C w) = 1/kappa for every unit w;
  2. a scalar Gaussian posterior: precisions add, the mean is precision
     weighted;
  3. an entry measured twice (from two measured columns, by symmetry)
     enters the marginal through its precision-weighted mean with the
     summed precision, and its contrast carries no kappa;
  4. the marginal of one entry rises in either prior variance only while
     the residual exceeds the total variance, so each coordinate's
     maximizer lies in [0, max_k (r_k^2 - s_k - other term) / coefficient]
     (coordinate ascent with the other variance held);
  5. the first-order spread of an eigenvalue under independent entry
     perturbations, Var(lambda) = sum_a w_a^4 V_aa + 4 sum_{a<b} w_a^2
     w_b^2 V_ab;
  6. level repulsion: the smallest eigenvalue of a matrix with an
     uncertain coupling x to a higher level at gap g is a - x^2 / g +
     O(x^4), so an unmeasured coupling of variance V lowers the expected
     low eigenvalue by V / g. The first-order spread of an eigenvalue
     misses this; the code therefore samples the joint matrix posterior and
     reads the mean and spread of every sorted eigenvalue from the
     samples;
  7. the curvature at the stationary point: with the gradient along a
     mode modelled as f + lambda s + b s^2 / 2 (f the residual gradient
     component, b the cubic force coefficient the stencil's even residual
     measures), a stationary point exists on the model only when
     lambda^2 >= 2 b f, and the nearest one has curvature
     sign(lambda) sqrt(lambda^2 - 2 b f). Acceptance judges the Hessian at
     the accepted point (the validation stencil's rule). A measured
     negative-curvature certificate permits an oracle-checked downhill
     escape independently of the cubic model's stationary roots, as
     derive_measured_escape.py checks. When the measured sign remains
     unresolved, the cubic posterior can request a force target where
     its discriminant becomes decidable. That target solves
     lambda^2 - 2 |b| |f| = D_s, with D_s the one-spread discriminant
     error evaluated at the target force. A target below the stencil's
     force error h s is beyond the search's resolution.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main() -> None:
    kappa = sp.symbols("kappa", positive=True)
    # 1. Rotation invariance in three dimensions.
    w = sp.Matrix(sp.symbols("w0:3", real=True))
    var_diag, var_off = 1 / kappa, 1 / (2 * kappa)
    quadratic_variance = sum(w[a] ** 4 * var_diag for a in range(3)) + 4 * sum(
        w[a] ** 2 * w[b] ** 2 * var_off for a in range(3) for b in range(a + 1, 3)
    )
    unit = {w[2]: sp.sqrt(1 - w[0] ** 2 - w[1] ** 2)}
    assert sp.simplify(quadratic_variance.subs(unit) - 1 / kappa) == 0

    # 2. Entrywise Gaussian-Gaussian posterior.
    m, p = sp.symbols("m p", real=True, positive=True)
    y1, y2, t1, t2, x = sp.symbols("y1 y2 tau1 tau2 x", real=True)
    log_post = -p * (x - m) ** 2 / 2 - t1 * (x - y1) ** 2 / 2 - t2 * (x - y2) ** 2 / 2
    mode = sp.solve(sp.diff(log_post, x), x)[0]
    assert sp.simplify(mode - (p * m + t1 * y1 + t2 * y2) / (p + t1 + t2)) == 0
    assert sp.simplify(-sp.diff(log_post, x, 2) - (p + t1 + t2)) == 0

    # 3. Two measurements of one entry: the marginal factorizes into the
    # precision-weighted mean (variance a v + 1/(tau1 + tau2)) and the
    # contrast (variance 1/tau1 + 1/tau2, free of v).
    a, v = sp.symbols("a v", positive=True)
    tau1, tau2 = sp.symbols("tau1 tau2", positive=True)
    C = a * v * sp.ones(2, 2) + sp.diag(1 / tau1, 1 / tau2)
    r = sp.Matrix([y1 - m, y2 - m])
    joint = (
        -sp.Rational(1, 2) * sp.log(C.det())
        - sp.Rational(1, 2) * (r.T * C.inv() * r)[0, 0]
    )
    mean = (tau1 * y1 + tau2 * y2) / (tau1 + tau2) - m
    contrast = y1 - y2
    s = 1 / (tau1 + tau2)
    split = (
        -sp.Rational(1, 2) * sp.log(a * v + s)
        - mean**2 / (2 * (a * v + s))
        - sp.Rational(1, 2) * sp.log(1 / tau1 + 1 / tau2)
        - contrast**2 / (2 * (1 / tau1 + 1 / tau2))
    )
    assert sp.simplify(sp.expand_log(joint - split, force=True)) == 0

    # 4. Bracket of the marginal maximizer in either prior variance.
    rr, ss, bb_rel, uu = sp.symbols("r s b u", positive=True)
    total = a * v + bb_rel * uu + ss
    term = -sp.Rational(1, 2) * sp.log(total) - rr**2 / (2 * total)
    derivative_v = sp.simplify(sp.diff(term, v) * 2 * total**2 / a)
    assert sp.simplify(derivative_v - (rr**2 - total)) == 0
    derivative_u = sp.simplify(sp.diff(term, uu) * 2 * total**2 / bb_rel)
    assert sp.simplify(derivative_u - (rr**2 - total)) == 0

    # 4b. An eigenvalue error e_k on the surrogate mode v_k enters entry
    # (a, b) of any orthonormal basis Q as e_k W_ak W_bk with W = Q^T V, so
    # its variance coefficient there is W_ak^2 W_bk^2 (and lambda_k^2 times
    # that for the relative part); the couplings keep their own variance.
    e_k = sp.Symbol("e_k", real=True)
    W = sp.Matrix(2, 2, sp.symbols("W00 W01 W10 W11", real=True))
    perturbation = e_k * W[:, 0] * W[:, 0].T
    assert sp.simplify(perturbation[0, 1] - e_k * W[0, 0] * W[1, 0]) == 0

    # 5. First-order eigenvalue perturbation under independent entries.
    names = {
        (i, j): sp.Symbol(f"e{i}{j}", real=True) for i in range(3) for j in range(i, 3)
    }
    E = sp.Matrix(3, 3, lambda i, j: names[(min(i, j), max(i, j))])
    first_order = (w.T * E * w)[0, 0]
    variances = {key: sp.Symbol(f"V{key[0]}{key[1]}", positive=True) for key in names}
    variance = sum(
        sp.diff(first_order, names[key]) ** 2 * variances[key] for key in names
    )
    closed = sum(w[i] ** 4 * variances[(i, i)] for i in range(3)) + 4 * sum(
        w[i] ** 2 * w[j] ** 2 * variances[(i, j)]
        for i in range(3)
        for j in range(i + 1, 3)
    )
    assert sp.expand(variance - closed) == 0

    # 6. Level repulsion: the exact lowest eigenvalue of [[a, x], [x, b]]
    # expands as a - x^2 / (b - a) + O(x^4).
    aa, bb, xx = sp.symbols("a b x", real=True)
    gap = sp.Symbol("g", positive=True)
    two = sp.Matrix([[aa, xx], [xx, aa + gap]])
    lowest = min(two.eigenvals().keys(), key=lambda e: e.subs({xx: 0, aa: 0, gap: 1}))
    expansion = sp.series(lowest, xx, 0, 4).removeO()
    assert sp.simplify(expansion - (aa - xx**2 / gap)) == 0

    # 7. Stationarity floor on the cubic gradient model along a mode.
    f, lam, b, sv = sp.symbols("f lambda b s", real=True)
    gradient = f + lam * sv + b * sv**2 / 2
    roots = sp.solve(sp.Eq(gradient, 0), sv)
    discriminant = lam**2 - 2 * b * f
    curvatures = [sp.simplify(sp.diff(gradient, sv).subs(sv, root)) for root in roots]
    # The two stationary points carry curvatures -sqrt(D) and +sqrt(D).
    assert {sp.simplify(c**2 - discriminant) for c in curvatures} == {0}
    # Nearest root: with lambda > 0 and b > 0 (so b f decides existence) the
    # root (-lambda + sqrt(D)) / b is the nearer one and its curvature is
    # +sqrt(D), the sign of lambda; the mirrored case follows by s -> -s.
    near = (-lam + sp.sqrt(discriminant)) / b
    far = (-lam - sp.sqrt(discriminant)) / b
    positive = {lam: sp.Symbol("L", positive=True), b: sp.Symbol("B", positive=True)}
    d_sym = sp.Symbol("D", positive=True)
    near_abs = sp.Abs(
        near.subs(positive).subs(sp.sqrt(discriminant.subs(positive)), d_sym)
    )
    far_abs = sp.Abs(
        far.subs(positive).subs(sp.sqrt(discriminant.subs(positive)), d_sym)
    )
    L, B = positive[lam], positive[b]
    # |near| = |L - D| / B <= (L + D) / B = |far| for every D >= 0.
    assert sp.simplify(far_abs - (L + d_sym) / B) == 0
    assert sp.simplify(near_abs - sp.Abs(L - d_sym) / B) == 0
    assert (
        sp.simplify(sp.diff(gradient, sv).subs(sv, near) - sp.sqrt(discriminant)) == 0
    )
    # Existence: D >= 0 iff lambda^2 >= 2 b f; with b f <= 0 it always holds.
    assert sp.simplify(discriminant.subs(f, 0) - lam**2) == 0
    # The force target of the certificate: the |f| at which the discriminant
    # exceeds zero by its own one-spread error. With independent Gaussian
    # errors s_c, s_f, s_b on lambda, f and b, the discriminant's first-order
    # variance is (2 lambda s_c)^2 + (2 b s_f)^2 + (2 f s_b)^2 (the linear
    # propagation checked below), and at the target the stationary
    # curvature's magnitude is sqrt of that spread, its sign decidable at
    # one spread. A target below the stencil's force error h s (the force at
    # the stencil points is known no better) is not decidable by any search
    # the stencil judges; the point's index then stands.
    s_c, s_f, s_b = sp.symbols("s_c s_f s_b", positive=True)
    variance = sum(
        (sp.diff(discriminant, v) * sv) ** 2
        for v, sv in ((lam, s_c), (f, s_f), (b, s_b))
    )
    assert (
        sp.simplify(
            variance - ((2 * lam * s_c) ** 2 + (2 * b * s_f) ** 2 + (2 * f * s_b) ** 2)
        )
        == 0
    )
    spread = sp.Symbol("D_s", positive=True)
    target = sp.solve(sp.Eq(discriminant, spread), f)[0]
    assert sp.simplify(target - (lam**2 - spread) / (2 * b)) == 0
    # The spread depends on the target force through the cubic uncertainty.
    # Solve A - B t = sqrt(Z^2 + S^2 t^2), with A > Z >= 0. Rationalizing
    # the smaller root covers B = 0 and avoids cancellation when A ~= Z.
    A = sp.Symbol("A", positive=True)
    B, Z, S = sp.symbols("B Z S", nonnegative=True)
    margin = A**2 - Z**2
    radical = sp.sqrt(B**2 * Z**2 + S**2 * margin)
    t = margin / (A * B + radical)
    assert sp.simplify((A - B * t) ** 2 - Z**2 - S**2 * t**2) == 0
    # The remaining mean discriminant is nonnegative, selecting the
    # unsquared equation as well as its quadratic elimination.
    assert sp.simplify(A - B * t - (A * radical + B * Z**2) / (A * B + radical)) == 0
    ratio = Z / A
    scaled_radical_squared = (B * ratio) ** 2 + S**2 * (1 - ratio) * (1 + ratio)
    assert sp.simplify(scaled_radical_squared - radical**2 / A**2) == 0
    # A > Z >= 0 makes both radicals nonnegative, so their squared
    # identity supplies sqrt(scaled_radical_squared) = radical / A.
    scaled = (A - Z) * (1 + ratio) / (B + radical / A)
    assert sp.simplify(scaled - t) == 0
    print(
        "smoothed index certificate: prior invariance, posterior, marginal "
        "bracket, eigenvalue spread, level repulsion, stationary curvature "
        "and force target verified"
    )


if __name__ == "__main__":
    main()
