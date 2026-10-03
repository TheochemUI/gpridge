"""Exact representable steps distinguish stagnation from a small trust radius."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import hashlib
import json
from pathlib import Path

import sympy as sp

epsilon = sp.Rational(1, 2**52)
reference = sp.Integer(-2)
steps = [sp.Rational(1, 2**power) for power in (20, 30)]
for step in steps:
    candidate = reference + step
    assert sp.Rational(float(candidate)) == candidate
    assert sp.Rational(float(candidate) - float(reference)) == step
    assert step**2 < sp.Rational(1, 10**12)
    assert step > 8 * epsilon * max(1, abs(reference), abs(candidate))

print(
    json.dumps(
        {
            "status": "proved",
            "sympy_version": sp.__version__,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "binary64_exact_steps": [str(step) for step in steps],
            "squared_distance_cutoff": "1/1000000000000",
            "roundoff_threshold": str(8 * epsilon * abs(reference)),
            "scope": "Small representable motion cannot certify a repeated geometry.",
        },
        indent=2,
    )
)
