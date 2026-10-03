"""Verify Gaussian conditioning at a measured force channel."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as s

variance, noise = s.symbols("variance noise", positive=True)
mean, measured = s.symbols("mean measured", real=True)
gain = variance / (variance + noise)
posterior_mean = mean + gain * (measured - mean)
posterior_variance = variance - gain * variance
assert s.simplify(posterior_variance - variance * noise / (variance + noise)) == 0
assert (
    s.simplify(
        measured - posterior_mean - noise / (variance + noise) * (measured - mean)
    )
    == 0
)
assert s.simplify(noise - posterior_variance) == noise**2 / (variance + noise)
assert s.simplify(variance - posterior_variance) == variance**2 / (variance + noise)

# A coupled energy/force block has the same posterior in covariance and
# precision form. The runtime checks the resulting physical force norm.
a, b, c, re, rf = s.symbols("a b c re rf", positive=True)
covariance = s.Matrix([[a, b], [b, c]])
likelihood = s.diag(re, rf)
conditioned = covariance - covariance * (covariance + likelihood).inv() * covariance
precision_form = (covariance.inv() + likelihood.inv()).inv()
assert all(s.factor(x) == 0 for x in conditioned - precision_form)

# A broad predictive variance can resolve below a requested tolerance once
# the measured value is assimilated, with the kernel held fixed.
example = {variance: s.Integer(1), noise: s.Rational(1, 10000)}
assert posterior_variance.subs(example) < s.Rational(1, 100)
assert variance.subs(example) > s.Rational(1, 100)
print(
    json.dumps(
        {
            "scalar_variance_and_residual": True,
            "coupled_precision_identity": True,
            "conditioning_resolves_broad_prediction": True,
        }
    )
)
