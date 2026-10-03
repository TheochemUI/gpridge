"""Exact agreement of affine force changes on nonmonotone dimer steps.

For a measured change a and model change b, define
rho = 1 - ||a-b|| / max(||a||, ||b||).
The triangle inequality gives -1 <= rho <= 1 for nonzero changes.
The no-change case supplies no radius information and is assigned 1/2.
This is a model-accuracy criterion, not a convergence theorem.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import hashlib
import json
from pathlib import Path

import sympy as sp

scale = sp.symbols("scale", positive=True)
bias = sp.Matrix(sp.symbols("b0 b1", real=True))
reference = scale * sp.Matrix([sp.Rational(8, 100), 0])
change = scale * sp.Matrix([sp.Rational(1, 100), sp.Rational(2, 100)])
trial = reference + change
predicted_change = sp.simplify((trial + bias) - (reference + bias))
assert predicted_change == change
assert sp.simplify(1 - (change - predicted_change).norm() / change.norm()) == 1
assert sp.simplify(1 - (change + predicted_change).norm() / change.norm()) == -1
merit_reduction = sp.expand(reference.dot(reference) - trial.dot(trial))
assert merit_reduction == -sp.Rational(21, 10000) * scale**2

print(
    json.dumps(
        {
            "status": "proved",
            "sympy_version": sp.__version__,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "exact_model_agreement": "1",
            "opposite_change_agreement": "-1",
            "force_merit_reduction": str(merit_reduction),
            "constant_bias_change_error": "0",
            "bound_argument": "||a-b|| <= ||a||+||b|| <= 2 max(||a||,||b||)",
            "scope": "Radius adaptation measures model accuracy; oracle acceptance and saddle index remain separate.",
        },
        indent=2,
    )
)
