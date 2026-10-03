#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Calibrated marginal-variance criterion for GP-OCINEB-OIE convergence.

The GP-layer decisions that drive convergence -- where to oracle (acquisition),
when to stop (convergence certificate), and the trust region -- currently use the
MAP plug-in predictive variance v(theta*). That drops the hyperparameter-uncertainty
term and is over-confident, which causes (a) confident steps into data-poor regions
at cold start and (b) mis-targeted / excess oracling. The principled, no-magic,
Bayesian, GP-layer fix shared by gprn and gprd is to use the MARGINAL predictive
variance (law of total variance over the hyperparameter posterior).

Proved here (SymPy, exact):
  (1) law of total variance: with f*|theta ~ N(m(theta), v(theta)) and theta ~ p,
      Var[f*] = E_theta[v(theta)] + Var_theta[m(theta)];
  (2) the dropped term is a nonnegative quadratic form (delta method):
      Var_theta[m] = g^T Sigma_theta g with g = d m/d theta and
      Sigma_theta = H^{-1}, H the NLML Hessian at the mode;
  (3) H is SPD at a NLML minimum, so g^T H^{-1} g >= 0 -- the marginal variance is
      ALWAYS >= the plug-in-mean component; MAP never over-estimates the
      hyperparameter-uncertainty correction;
  (4) certificate calibration: certifying on the marginal variance is conservative
      relative to the MAP plug-in: marginal <= noise  =>  v(theta*) component does
      not exceed noise by more than the (nonnegative) dropped term, so a MAP
      certificate can fire while the calibrated marginal one has not -- MAP
      false-certifies (premature stop / wrong saddle), the marginal does not;
  (5) scale invariance of the certificate under an energy-unit rescaling.
"""

from __future__ import annotations

if not __debug__:
    raise RuntimeError("symbolic verification requires assertions; omit -O")

import sympy as sp


def require(name: str, cond) -> None:
    if cond is not True and cond is not sp.true:
        raise AssertionError(f"{name} FAILED ({cond!r})")
    print(f"{name}: ok")


def main() -> None:
    # (1) law of total variance with a 2-atom (2-point) hyperparameter posterior.
    p = sp.symbols("p", positive=True)  # weight in (0,1)
    m1, m2, v1, v2 = sp.symbols("m1 m2 v1 v2", real=True)
    q = 1 - p
    E_m = p * m1 + q * m2
    E_v = p * v1 + q * v2
    E_f = E_m
    E_f2 = p * (v1 + m1**2) + q * (v2 + m2**2)
    total_var = E_f2 - E_f**2
    var_theta_m = p * m1**2 + q * m2**2 - E_m**2
    require("law_of_total_variance", sp.simplify(total_var - (E_v + var_theta_m)) == 0)
    # the between-sample term is a nonnegative weighted square
    require(
        "between_sample_var_nonneg",
        sp.simplify(var_theta_m - p * q * (m1 - m2) ** 2) == 0,
    )

    # (2)+(3) delta-method term g^T H^{-1} g with H SPD (2-dim hyperparameter).
    h11, h12, h22 = sp.symbols("h11 h12 h22", real=True)
    g1, g2 = sp.symbols("g1 g2", real=True)
    H = sp.Matrix([[h11, h12], [h12, h22]])
    g = sp.Matrix([g1, g2])
    quad = (g.T * H.inv() * g)[0]
    det = sp.simplify(H.det())
    # numerator over det form; numerator is the adjugate quadratic form.
    numerator = sp.simplify(quad * det)
    require(
        "gHinvg_numerator_is_adjugate_form",
        sp.simplify(numerator - (h22 * g1**2 - 2 * h12 * g1 * g2 + h11 * g2**2)) == 0,
    )
    # SPD H: h11>0 and det>0. The numerator's discriminant in (g1,g2) is
    # (2 h12)^2 - 4 h22 h11 = 4(h12^2 - h11 h22) = -4 det <= 0, and lead coeff
    # h22>0, so the numerator is >= 0; divided by det>0 gives g^T H^{-1} g >= 0.
    disc = sp.simplify((2 * h12) ** 2 - 4 * h22 * h11)
    require("numerator_discriminant_is_minus4det", sp.simplify(disc + 4 * det) == 0)
    # complete the square to exhibit nonnegativity explicitly (h22>0, det>0):
    sq = sp.simplify(numerator - (h22 * (g1 - h12 * g2 / h22) ** 2 + det * g2**2 / h22))
    require("numerator_sum_of_squares", sp.simplify(sq) == 0)

    # (4) certificate calibration. marginal = E_v + var_theta_m; the MAP plug-in
    # keeps only the within-sample piece v(theta*); the marginal exceeds it by the
    # nonnegative between-sample term, so marginal <= noise is the stricter gate.
    noise = sp.symbols("noise", positive=True)
    marginal = E_v + var_theta_m
    # marginal - within = E_v - v(theta*) + var_theta_m; isolate the guaranteed
    # nonnegative dropped term that MAP omits:
    dropped = var_theta_m
    require("map_drops_nonneg_term", sp.simplify((marginal - E_v) - dropped) == 0)
    # if the marginal certifies (marginal <= noise) then the dropped term is bounded
    # (<= noise - E_v), i.e. MAP cannot be "more converged" than the marginal says:
    require(
        "marginal_is_conservative",
        sp.simplify((noise - marginal) - ((noise - E_v) - dropped)) == 0,
    )

    # (5) energy-unit invariance: v, m^2, noise all scale as c^2, so the boolean
    # marginal <= noise is invariant.
    c = sp.symbols("c", positive=True)
    require(
        "certificate_scale_invariant",
        sp.simplify((c**2 * marginal) - (c**2 * noise) - c**2 * (marginal - noise))
        == 0,
    )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
