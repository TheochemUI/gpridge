# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13,<2"]
# ///
"""Tied pair-type length scales and the evidence rule that releases one.

The base pair types (element and reaction role, the bond-graph split) carry
one length scale each. A SOAP sub-type c of base type p starts tied to its
parent: log l_c = log l_p. The optimizer works on the group parameters
theta (one per group), the kernel on the fine log lengths w = J theta with
J the membership matrix, so for any objective F(w)

    dF/dtheta = J^T dF/dw,

the gradient of a group is the sum of its members' fine gradients, and a
stationary point of the tied problem is exactly J^T grad F = 0 (checked
below on a three-type instance). The code keeps the fine storage: each
group's leader is the optimizer's parameter and carries J^T grad F, the
members are held at the leader's value, so the optimizer solves the base
problem itself; the averaging projector P (also checked) has the same
stationary points but scales the gradient by the group size.

The seed and the prior anchor of a group are the base type's own
statistic: with s_t^2 = sum_{f in t} var(q_f) the motion scale of fine
type t, the pooled scale of a group G is sqrt(sum_{t in G} s_t^2) =
sqrt(sum_{f in G} var(q_f)), the scale of the union of its pairs, so a
model with every type tied seeds and anchors exactly as the base model.

Releasing a child from its group adds one parameter. With g the fine
gradient of the negative log marginal likelihood at the tied value and h
its curvature there, the released optimum lies at delta = -g / h and lowers
the objective by g^2 / (2 h) (the quadratic model). Laplace's approximation
of the marginal likelihood with a flat prior of width tau on delta charges
an Occam factor of 0.5 log(h tau^2 / (2 pi)) for the parameter, whose
n-dependence is the 0.5 log n of the Bayesian information criterion once
h grows with the row count; the rule applied is the BIC form,

    release c  iff  g_c^2 / (2 h_c) > 0.5 log n,

checked here on a quadratic objective where the Laplace integral is exact.

In the code the rule screens a trial release and the decision stands on
the realized change of the fitted objective: each fit's realized gain
less 0.5 log n feeds Page's cumulative sum per type, floored at zero, and
the type is released when the sum reaches 0.5 log n (Page 1954). The
curvatures h_c of the screen are Hutchinson estimates of the Hessian
diagonal from gradient differences along random sign vectors (Bekas,
Kokiopoulou and Saad 2007), refined by exact probes of the coordinates
still ambiguous to one standard error.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main() -> None:
    # Three fine types, two groups: {0, 1} tied to theta0 and {2} to theta1.
    # A general quadratic objective stands in for the marginal likelihood.
    w0, w1, w2 = sp.symbols("w0 w1 w2", real=True)
    t0, t1 = sp.symbols("theta0 theta1", real=True)
    J = sp.Matrix([[1, 0], [1, 0], [0, 1]])
    A = sp.Matrix(3, 3, sp.symbols("a0:9", real=True))
    A = (A + A.T) / 2
    b = sp.Matrix(sp.symbols("b0:3", real=True))
    w = sp.Matrix([w0, w1, w2])
    theta = sp.Matrix([t0, t1])
    F = (sp.Rational(1, 2) * (w.T * A * w) + b.T * w)[0, 0]
    tied = dict(zip(w, J * theta))
    F_theta = F.subs(tied)
    grad_w = sp.Matrix([sp.diff(F, v) for v in w])
    for k, tk in enumerate(theta):
        lhs = sp.diff(F_theta, tk)
        rhs = (J.T * grad_w)[k].subs(tied)
        assert sp.expand(lhs - rhs) == 0
    # The averaging projector P = J (J^T J)^-1 J^T has the same stationary
    # points: P grad = 0 iff J^T grad = 0, since J^T P = J^T.
    P = J * (J.T * J).inv() * J.T
    assert sp.simplify(J.T * P - J.T) == sp.zeros(2, 3)

    # Quadratic objective in one released parameter: exact release gain.
    g, h, n, tau = sp.symbols("g h n tau", positive=True)
    delta = sp.symbols("delta", real=True)
    quadratic = g * delta + sp.Rational(1, 2) * h * delta**2
    optimum = sp.solve(sp.diff(quadratic, delta), delta)[0]
    assert sp.simplify(optimum + g / h) == 0
    gain = -quadratic.subs(delta, optimum)
    assert sp.simplify(gain - g**2 / (2 * h)) == 0

    # Laplace: the evidence of the released model against the tied one
    # under a flat prior of width tau on delta is exp(gain) * sqrt(2 pi / h) / tau,
    # so its log is gain - 0.5 log(h tau^2 / (2 pi)).
    x = sp.symbols("x", real=True)
    integral = sp.integrate(
        sp.exp(-(g * x + sp.Rational(1, 2) * h * x**2)), (x, -sp.oo, sp.oo)
    )
    log_evidence = sp.simplify(sp.log(integral / tau))
    assert (
        sp.simplify(
            log_evidence - (gain - sp.Rational(1, 2) * sp.log(h * tau**2 / (2 * sp.pi)))
        )
        == 0
    )
    # With h proportional to the row count the Occam term is 0.5 log n plus a constant in n.
    c = sp.symbols("c", positive=True)
    occam = sp.Rational(1, 2) * sp.log((c * n) * tau**2 / (2 * sp.pi))
    assert sp.simplify(sp.diff(occam, n) - 1 / (2 * n)) == 0

    # Hutchinson: for Rademacher z the expectation of z_i (H z)_i is H_ii.
    H = sp.Matrix(2, 2, sp.symbols("H00 H01 H01 H11", real=True))
    diag_estimate = 0
    for z0 in (1, -1):
        for z1 in (1, -1):
            z = sp.Matrix([z0, z1])
            diag_estimate += sp.Rational(1, 4) * z[0] * (H * z)[0]
    assert sp.simplify(diag_estimate - H[0, 0]) == 0
    # Pooled motion scale: the group's sqrt of summed squares equals the
    # scale of the union of features.
    v = sp.symbols("v0:5", positive=True)
    s_a = sp.sqrt(v[0] + v[1])
    s_b = sp.sqrt(v[2] + v[3] + v[4])
    assert sp.simplify(sp.sqrt(s_a**2 + s_b**2) - sp.sqrt(sum(v))) == 0
    print("tied length-scale gradient and evidence rule verified")

    from derive_grouped_pair_contraction import main as verify_grouped_contractions

    verify_grouped_contractions()


if __name__ == "__main__":
    main()
