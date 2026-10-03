"""Kernel-drift budget under an empirical variance calibration (SymPy check).

The band relaxes on the surrogate until an image has moved a kernel distance
d_max from its data (the drift budget). For a squared-exponential kernel in
that distance, k(d) = exp(-d^2 / (2 l^2)), the predictive variance of a
point at distance d from a single observation is v(d) = s2 (1 - k(d)^2),
which for d << l is s2 d^2 / l^2: the predictive standard deviation grows
linearly with the distance. The measured calibration kappa (squared force
error over reported variance at the last acquisition, floored at one) says
the surrogate's spread is kappa times what it reports. The distance at which
the calibrated spread reaches a tolerance tau is therefore

    d_tau(kappa) = d_tau(1) / sqrt(kappa),

so the drift budget scales by kappa^(-1/2): unchanged for a surrogate that
predicted its measurement, shorter for one that was wrong by many standard
deviations, with no new constant.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp

d, length, s2, kappa, tau = sp.symbols("d l s2 kappa tau", positive=True)
k = sp.exp(-(d**2) / (2 * length**2))
variance = s2 * (1 - k**2)
small = sp.series(variance, d, 0, 4).removeO()
assert sp.simplify(small - s2 * d**2 / length**2) == 0
sd_calibrated = sp.sqrt(kappa * s2 * d**2 / length**2)
d_tau = sp.solve(sp.Eq(sd_calibrated, tau), d)[0]
d_one = d_tau.subs(kappa, 1)
assert sp.simplify(d_tau / d_one - 1 / sp.sqrt(kappa)) == 0
print("d_tau(kappa) / d_tau(1) =", sp.simplify(d_tau / d_one))
# The exact (non-series) radius has the same monotone dependence: solving
# kappa s2 (1 - exp(-d^2/l^2)) = tau^2 gives d^2 = -l^2 log(1 - tau^2/(kappa s2)),
# decreasing in kappa.
d2_exact = -(length**2) * sp.log(1 - tau**2 / (kappa * s2))
assert sp.simplify(sp.diff(d2_exact, kappa)) == sp.simplify(
    -(length**2) * tau**2 / (kappa**2 * s2 * (1 - tau**2 / (kappa * s2)))
)
print("exact radius decreases with kappa:", sp.simplify(sp.diff(d2_exact, kappa)) < 0)
