"""Exact downhill-step identities for measured negative-curvature recovery."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp

length, curvature, quartic = sp.symbols("s k b", positive=True)
energy = -curvature * length**2 / 2 + quartic * length**4 / 4
factored = -(length**2) * (2 * curvature - quartic * length**2) / 4
assert sp.expand(energy - factored) == 0
fraction = sp.symbols("fraction", positive=True)
within = sp.factor(energy.subs(length, sp.sqrt(curvature / quartic) * fraction))
assert (
    sp.simplify(within + curvature**2 * fraction**2 * (2 - fraction**2) / (4 * quartic))
    == 0
)

# The same quadratic surface admits both radii, but its energy progress is
# quadratic in the accepted distance. A surrogate radius supplies no bound
# on the true surface once each candidate's energy is measured independently.
small, proposed = sp.Rational(1, 500), sp.Rational(1, 20)
quadratic = energy.subs({curvature: sp.Rational(1, 10), quartic: 0})
assert quadratic.subs(length, proposed) < quadratic.subs(length, small) < 0
ratio = sp.cancel(quadratic.subs(length, proposed) / quadratic.subs(length, small))
assert ratio == 625

print(
    json.dumps(
        {
            "status": "proved",
            "sympy_version": sp.__version__,
            "quartic_factorization_error": "zero",
            "quadratic_energy_progress_ratio": str(ratio),
            "assumptions": [
                "The escape direction has measured negative curvature.",
                "Each accepted escape has a measured energy strictly below the center.",
                "The geometric step and contact constraints hold independently.",
                "Quartic descent holds for 0 < s < sqrt(2*k/b).",
                "A surrogate trust radius does not constrain an independently measured line search.",
            ],
        },
        indent=2,
    )
)
