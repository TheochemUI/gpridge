"""Derive the physical error bound for an anchored force model."""
import json

import sympy as s

a, b, x = s.symbols("a b x", positive=True)
gradient = a * x
step = -gradient / b
predicted_change = b * step
measured_change = a * step
trial = a * (x + step)
error = measured_change - predicted_change
assert s.simplify(gradient + predicted_change) == 0
assert s.simplify(trial - error) == 0
assert s.simplify(trial / gradient - (1 - a / b)) == 0

# A model with one third of the true stiffness reverses the force and
# doubles its magnitude. A sufficiently broad likelihood still accepts it.
ratio = s.simplify((trial / gradient).subs(a, 3 * b))
assert ratio == -2
assert s.simplify((3 * gradient)**2 - error.subs(a, 3 * b)**2).subs(a, 3 * b) > 0

reference, true_change, model_change = s.symbols("g dg dp", real=True)
assert s.expand((reference + true_change) - (reference + model_change)) == true_change - model_change
print(json.dumps({"anchored_error_identity": True,
                  "model_root_error_identity": True,
                  "counterexample_force_ratio": str(ratio)}))
