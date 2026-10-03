"""Exact force-merit agreement under a constant surrogate gradient offset."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import hashlib
import json
from pathlib import Path

import sympy as sp

h, a, c, d, g0, g1, b0, b1 = sp.symbols("h a c d g0 g1 b0 b1", real=True)
step = sp.Matrix([h, 2 * h])
measured = sp.Matrix([g0, g1])
hessian = sp.Matrix([[a, c], [c, d]])
bias = sp.Matrix([b0, b1])
truth = measured + hessian * step
model_reference = measured + bias
model_trial = truth + bias
consistent = measured + model_trial - model_reference
assert sp.simplify(consistent - truth) == sp.zeros(2, 1)
actual_reduction = measured.dot(measured) - truth.dot(truth)
predicted_reduction = measured.dot(measured) - consistent.dot(consistent)
assert sp.expand(predicted_reduction - actual_reduction) == 0
assert consistent.subs(h, 0) == measured

reference = sp.Rational(8, 100)
trial = sp.Rational(7, 100)
offset = sp.Rational(8, 100)
raw_reduction = reference**2 - (trial + offset) ** 2
corrected_reduction = reference**2 - trial**2
assert raw_reduction < 0 < corrected_reduction

print(
    json.dumps(
        {
            "status": "proved",
            "sympy_version": sp.__version__,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "constant_bias_gradient_error": "0",
            "constant_bias_merit_error": "0",
            "zero_step_gradient_error": "0",
            "uncorrected_reduction": str(raw_reduction),
            "corrected_reduction": str(corrected_reduction),
            "assumptions": [
                "Reference and trial surrogate gradients use the same fitted model.",
                "The reference gradient is measured on the true potential.",
                "This correction defines the local trust model; it does not change oracle acceptance.",
            ],
        },
        indent=2,
    )
)
