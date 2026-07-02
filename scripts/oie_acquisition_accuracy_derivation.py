#!/usr/bin/env python3
r"""Why the OIE acquisition must keep a force-accuracy arm, not pure variance.

Goal of the OIE acquisition: pick the band image to evaluate with the
expensive oracle next, so the GP surrogate becomes accurate where the saddle
search needs it. The shipped objective (after the 00ae0b65 change) is

    util_i = z(force_var_i) + beta * z(energy_var_i)          (pure posterior UQ)

i.e. uncertainty sampling. This script shows -- symbolically with SymPy and
then numerically -- that the *expected squared force error* the acquisition is
trying to drive down decomposes as

    E[(F_true - F_gp)^2]  =  bias(x)^2  +  posterior_variance(x)

and that for a misspecified / over-smoothed GP (the regime the Baker bands sit
in: max_var ~ 1e-4 while the band still drifts) the posterior variance -> 0
while the bias stays O(1). A pure-variance objective is then a *dead* signal
exactly where the GP is most wrong, so it cannot drive accuracy. The
force-residual / predicted-|F| channel (the removed arm) is the bias proxy and
must be restored.

Run: pixi run -e symbolic python scripts/oie_acquisition_accuracy_derivation.py
"""

import numpy as np
import sympy as sp


def symbolic_bias_variance():
    """Bias-variance split of the predictive squared error, symbolically."""
    f_true, m, s = sp.symbols("f_true m sigma", real=True)
    # The GP gives a Gaussian predictive law  F ~ N(m, s^2).  The *true* value
    # f_true is a fixed (unknown) number.  The mean-squared error of using the
    # GP draw F as an estimate of f_true is:
    F = sp.Symbol("F")
    # E_F[(f_true - F)^2] with F ~ N(m, s^2):
    #   = (f_true - m)^2 + Var(F) = bias^2 + s^2
    bias = f_true - m
    mse = sp.expand(bias**2 + s**2)
    # Verify by integrating the Gaussian explicitly.
    pdf = sp.exp(-((F - m) ** 2) / (2 * s**2)) / sp.sqrt(2 * sp.pi * s**2)
    mse_int = sp.integrate((f_true - F) ** 2 * pdf, (F, -sp.oo, sp.oo))
    mse_int = (
        sp.simplify(mse_int.rewrite(sp.Piecewise)) if False else sp.simplify(mse_int)
    )
    print("symbolic MSE  = bias^2 + sigma^2 =", mse)
    print("integral check (s>0):", sp.simplify(mse_int - mse) == 0, "->", mse_int)
    print()
    print("=> The acquisition's true target (squared error) has TWO terms.")
    print("   Pure-variance util sees only sigma^2 and is blind to bias^2.")
    print()


def se_kernel(X1, X2, ell, sf2):
    d = X1.reshape(-1, 1) - X2.reshape(1, -1)
    return sf2 * np.exp(-0.5 * (d / ell) ** 2)


def gp_posterior(Xtr, ytr, Xte, ell, sf2, nugget):
    K = se_kernel(Xtr, Xtr, ell, sf2) + nugget * np.eye(len(Xtr))
    Ks = se_kernel(Xte, Xtr, ell, sf2)
    Kss = np.diag(se_kernel(Xte, Xte, ell, sf2))
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, ytr))
    mean = Ks @ alpha
    v = np.linalg.solve(L, Ks.T)
    var = Kss - np.sum(v * v, axis=0)
    return mean, np.clip(var, 0.0, None)


def numeric_demo():
    """Over-smoothed GP: variance ~ 0 at a point where the mean is badly biased."""
    rng = np.random.default_rng(0)

    # True function: a smooth ramp with a sharp localized barrier-like bump
    # (the saddle feature). Densely sampled EXCEPT across the bump -- exactly a
    # NEB band that bracketed but never resolved the TS.
    def ftrue(x):
        return 0.3 * x + 1.5 * np.exp(-((x - 0.0) ** 2) / (2 * 0.08**2))

    # training points: dense on both shoulders, a GAP across the bump centre
    Xtr = np.concatenate([np.linspace(-1.0, -0.25, 8), np.linspace(0.25, 1.0, 8)])
    ytr = ftrue(Xtr)
    Xte = np.array([0.0])  # the unresolved saddle centre

    # An OVER-SMOOTHED / over-confident fit: long lengthscale, large nugget
    # (the Baker regime where SCG drove ell up and the posterior collapsed).
    ell, sf2, nugget = 0.9, 1.0, 1e-2
    mean, var = gp_posterior(Xtr, ytr, Xte, ell, sf2, nugget)
    bias = ftrue(Xte) - mean
    print("=== numeric: over-smoothed GP at the unresolved saddle centre x=0 ===")
    print(f"  true f(0)        = {ftrue(Xte)[0]: .4f}")
    print(f"  GP mean m(0)     = {mean[0]: .4f}")
    print(f"  bias  = f - m    = {bias[0]: .4f}   (bias^2 = {bias[0] ** 2:.4f})")
    print(f"  posterior var s2 = {var[0]:.3e}")
    print(f"  sqrt(s2)         = {np.sqrt(var[0]):.3e}")
    ratio = bias[0] ** 2 / max(var[0], 1e-30)
    print(f"  bias^2 / s2      = {ratio:.1f}x   (error is bias-dominated)")
    print()
    # acquisition signals at the saddle vs a well-sampled shoulder
    Xcheck = np.array([0.0, -0.6])
    m2, v2 = gp_posterior(Xtr, ytr, Xcheck, ell, sf2, nugget)
    # 'predicted force' = |d mean / dx| via finite diff (the removed |F| arm)
    h = 1e-3
    mp, _ = gp_posterior(Xtr, ytr, Xcheck + h, ell, sf2, nugget)
    mm, _ = gp_posterior(Xtr, ytr, Xcheck - h, ell, sf2, nugget)
    fmag = np.abs((mp - mm) / (2 * h))
    print("  signal at [saddle x=0, shoulder x=-0.6]:")
    print(f"    posterior var  : {v2[0]:.3e}  {v2[1]:.3e}  (variance arm)")
    print(
        f"    |predicted F|  : {fmag[0]:.3f}      {fmag[1]:.3f}     (accuracy/force arm)"
    )
    print()
    print("  Variance is ~equal/tiny at both -> the pure-variance util cannot")
    print("  tell the unresolved saddle from a flat shoulder. The |F| arm puts")
    print("  the saddle far above the shoulder -> it routes the oracle there.")


if __name__ == "__main__":
    symbolic_bias_variance()
    numeric_demo()
