"""Exact counterexample to transporting a measured curvature sign."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp

q, t, separation = sp.symbols("q t separation", real=True)
energy = -(q**2) / 2 + q**4
curvature = sp.diff(energy, q, 2)
stencil = sp.expand(
    (
        sp.diff(energy, q).subs(q, q + separation)
        - sp.diff(energy, q).subs(q, q - separation)
    )
    / (2 * separation)
)
assert curvature.subs(q, 0) == -1
assert curvature.subs(q, sp.Rational(1, 2)) == 2
assert sp.expand(stencil - curvature) == 4 * separation**2
x0, x1, equilibrium = sp.symbols("x0 x1 equilibrium", real=True)
pair_energy = energy.subs(q, x1 - x0 - equilibrium)
assert sp.expand(pair_energy.subs({x0: x0 + t, x1: x1 + t}) - pair_energy) == 0
print(
    json.dumps(
        {
            "status": "proved",
            "origin_curvature": -1,
            "displaced_curvature": 2,
            "central_error": "4*h^2",
            "translation_invariant": True,
        }
    )
)
