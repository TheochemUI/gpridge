"""Derive the physical error bound for an anchored force model."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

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
assert s.simplify((3 * gradient) ** 2 - error.subs(a, 3 * b) ** 2).subs(a, 3 * b) > 0

reference, true_change, model_change = s.symbols("g dg dp", real=True)
assert (
    s.expand((reference + true_change) - (reference + model_change))
    == true_change - model_change
)
# An accurate change direction can still reverse the predicted merit change.
# The absolute error is below the reference force, so that bound alone cannot
# detect this non-descent trial.
reference_vector = s.Matrix([s.Rational(1, 10), 0])
predicted_vector = s.Matrix([0, s.Rational(2, 25)])
measured_vector = s.Matrix([0, s.Rational(11, 100)])
model_change = predicted_vector - reference_vector
true_change = measured_vector - reference_vector
error_vector = true_change - model_change
agreement = 1 - error_vector.norm() / true_change.norm()
assert agreement > s.Rational(3, 4)
assert error_vector.norm() < reference_vector.norm()
assert predicted_vector.norm() < reference_vector.norm() < measured_vector.norm()
assert (
    reference_vector.dot(reference_vector) - predicted_vector.dot(predicted_vector) > 0
)
assert reference_vector.dot(reference_vector) - measured_vector.dot(measured_vector) < 0
print(
    json.dumps(
        {
            "anchored_error_identity": True,
            "model_root_error_identity": True,
            "counterexample_force_ratio": str(ratio),
            "positive_agreement_can_reverse_descent": True,
        }
    )
)
