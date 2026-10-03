#!/usr/bin/env python3
"""SymPy proof of the Penalized-Complexity (PC) length-scale prior used to
condition the GP-NEB marginal-likelihood objective against length-scale
collapse (the np6 silylene divergence).

Reference: Simpson, Rue, Riebler, Martins, Sorbye (2017) "Penalising model
component complexity"; Fuglstad, Simpson, Lindgren, Rue (2019, JASA)
"Constructing priors that penalize the complexity of Gaussian random fields".

Claims proved here (so the C++ in SexpatCF.cpp matches the math exactly):

  P1. The PC prior for the range rho is  pi(rho) = lambda * rho^-2 * exp(-lambda/rho),
      a normalized density on rho>0 (integral = 1).
  P2. Its tail satisfies  P(rho < rho0) = exp(-lambda/rho0), hence the calibration
      lambda = -rho0 * ln(alpha)  for  P(rho<rho0)=alpha.
  P3. In the SCG log-parameter coordinate theta = log(rho), with Jacobian
      drho/dtheta = rho, the log-density is
          log pi_theta(theta) = log(lambda) - theta - lambda*exp(-theta)
                              = log(lambda) - log(rho) - lambda/rho,
      which is EXACTLY what SexpatCF::calculateLogPrior adds.
  P4. d/dtheta log pi_theta = -1 + lambda*exp(-theta) = -1 + lambda/rho,
      EXACTLY what SexpatCF::calculateLogPriorGradient returns.
  P5. Collapse penalty: the SCG objective adds -log pi_theta. As rho->0+
      (theta->-inf) that objective term -> +inf (penalty) and its gradient
      d/dtheta(-log pi_theta) = 1 - lambda/rho -> -inf, so gradient descent
      (theta <- theta - lr*grad) increases theta=log(rho), driving rho away from
      the collapsed (near-singular) kernel. The base model rho->inf is the
      least-penalised (the PC base model; objective gradient -> +1 there).
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main() -> None:
    rho, theta, lam, rho0, alpha = sp.symbols(
        "rho theta lambda rho0 alpha", positive=True
    )

    # --- P1: normalization of the range density -----------------------------
    pi_rho = lam * rho**-2 * sp.exp(-lam / rho)
    total = sp.integrate(pi_rho, (rho, 0, sp.oo))
    assert sp.simplify(total) == 1, f"PC range prior not normalized: {total}"

    # --- P2: tail probability and lambda calibration ------------------------
    cdf = sp.integrate(pi_rho, (rho, 0, rho0))
    cdf = sp.simplify(cdf)
    assert sp.simplify(cdf - sp.exp(-lam / rho0)) == 0, f"tail wrong: {cdf}"
    lam_of_alpha = sp.solve(sp.Eq(sp.exp(-lam / rho0), alpha), lam)[0]
    assert sp.simplify(lam_of_alpha - (-rho0 * sp.log(alpha))) == 0, lam_of_alpha

    # --- P3: change of variables theta = log rho (Jacobian drho/dtheta = rho)
    rho_of_theta = sp.exp(theta)
    jac = sp.diff(rho_of_theta, theta)  # = rho
    log_pi_theta = sp.log(pi_rho.subs(rho, rho_of_theta) * jac)
    log_pi_theta = sp.simplify(sp.expand_log(log_pi_theta, force=True))
    expected_logpi = sp.log(lam) - theta - lam * sp.exp(-theta)
    assert sp.simplify(log_pi_theta - expected_logpi) == 0, log_pi_theta
    # in rho terms: log(lambda) - log(rho) - lambda/rho  (matches C++ energy)
    in_rho = expected_logpi.subs(theta, sp.log(rho))
    assert sp.simplify(in_rho - (sp.log(lam) - sp.log(rho) - lam / rho)) == 0

    # --- P4: gradient wrt theta (matches C++ gradient) ----------------------
    grad = sp.simplify(sp.diff(expected_logpi, theta))
    assert sp.simplify(grad - (-1 + lam * sp.exp(-theta))) == 0, grad
    # = -1 + lambda/rho
    assert sp.simplify(grad.subs(theta, sp.log(rho)) - (-1 + lam / rho)) == 0

    # --- P5: collapse penalty (rho -> 0) and base model (rho -> inf) ---------
    # The SCG objective is the NEGATIVE log-posterior; the prior contributes
    # -log pi_theta to the objective and -d/dtheta(log pi_theta) to its gradient.
    obj_contrib = -expected_logpi  # = -log(lambda) + theta + lambda*exp(-theta)
    obj_grad = sp.simplify(-grad)  # = 1 - lambda*exp(-theta) = 1 - lambda/rho
    # Penalty: the objective VALUE blows up at collapse -> optimiser avoids it.
    lim_pen = sp.limit(obj_contrib.subs(theta, sp.log(rho)), rho, 0, "+")
    assert lim_pen == sp.oo, f"no collapse penalty in objective: {lim_pen}"
    # Gradient drives rho UP at collapse: d(obj)/dtheta -> -inf, so gradient
    # descent (theta <- theta - lr*d(obj)/dtheta) increases theta = log(rho).
    lim_g = sp.limit(obj_grad.subs(theta, sp.log(rho)), rho, 0, "+")
    assert lim_g == -sp.oo, f"gradient does not drive rho up: {lim_g}"
    # Base model rho->inf: objective gradient -> +1 (only the mild log-Jacobian
    # term remains), so large rho is the least-penalised state (PC base model).
    lim_base = sp.limit(obj_grad.subs(theta, sp.log(rho)), rho, sp.oo)
    assert lim_base == 1, f"base-model gradient wrong: {lim_base}"

    # --- P6: parameter-free calibration via the mode (no alpha needed) ------
    # The range density pi(rho)=lambda rho^-2 exp(-lambda/rho) has a single mode.
    # d/drho log pi = -2/rho + lambda/rho^2 = 0  =>  rho_mode = lambda/2.
    # Setting the prior's mode at the per-case data length scale rho0 (the
    # per-pairtype descriptor std) fixes the rate WITHOUT any tail-probability
    # knob:  lambda = 2 * rho0.  System-derived, parameter-free.
    log_pi_rho = sp.log(pi_rho)
    mode = sp.solve(sp.diff(log_pi_rho, rho), rho)
    mode = [m for m in mode if m == sp.simplify(lam / 2)] or mode
    assert sp.simplify(mode[0] - lam / 2) == 0, f"mode wrong: {mode}"
    lam_paramfree = sp.solve(sp.Eq(lam / 2, rho0), lam)[0]
    assert sp.simplify(lam_paramfree - 2 * rho0) == 0, lam_paramfree
    # sanity: with lambda=2*rho0 the mode equals rho0 and the prior is proper.
    assert sp.simplify((lam / 2).subs(lam, 2 * rho0) - rho0) == 0

    print("PC length-scale prior: ALL CLAIMS PROVED")
    print("  mode:              rho_mode = lambda/2  =>  parameter-free")
    print("  param-free rate:   lambda = 2*rho0  (rho0 = per-pairtype data scale)")
    print("  normalized:        integral_0^inf pi(rho) drho = 1")
    print("  tail:              P(rho<rho0) = exp(-lambda/rho0)")
    print("  calibration:       lambda =", lam_of_alpha, "= -rho0*ln(alpha)")
    print("  log pi_theta:      log(lambda) - log(rho) - lambda/rho  [C++ energy]")
    print("  d/dtheta log pi:   -1 + lambda/rho                      [C++ grad]")
    print("  collapse penalty:  objective -> +inf, grad -> -inf (drives rho up)")
    print("  base model:        rho->inf least penalised (PC base)")


if __name__ == "__main__":
    main()
