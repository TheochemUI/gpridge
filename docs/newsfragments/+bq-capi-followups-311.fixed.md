Fixed Bayesian quadrature C API, Julia binding, and GP output-scale follow-ups:

- Documented `GPR_ERR_UNSUPPORTED` on `gpr_bq_create`, `gpr_bq_reset`,
  `gpr_bq_integrate_measure_checked`, and `gpr_bq_integrate_uncertainty_checked`
  in `gpr_optim_c.h` and the C binding reference.
- Checked handle liveness and trained state before null output pointers in
  `gpr_bq_integrate_checked`, `gpr_bq_integrate_measure_checked`, and
  `gpr_bq_integrate_uncertainty_checked`, and reported the public entry point
  name in `gpr_last_error()`.
- Stopped `BayesianQuadratureModel::setLengthscales` and `setSignalVariance`
  from overwriting the configured hyperparameter mode with `Fixed`.
- Resolved `libgpr_optim` at runtime in `GPRidge.__init__()` so precompiled
  Julia caches relocate across library paths.
- Linked `dl` into the `fake_engine` test shared library and removed the
  duplicate C ABI 1.17 entry from the released `CHANGELOG.md` section.
- Rejected non-finite or non-positive output scales and calibration factors in
  `scaleTrainingVarianceToPhysical`, rejected non-convertible output scales
  (including underflow and overflow) in posterior covariance scaling
  consistently with `tryBorderedNoiseReport`, and rejected negative `y_scale`
  in `varianceScaleEnclosure`.
- Scoped the finiteness check in `StableBasisND::floorCertifiedSchurDiagonal`
  to relevant negative, non-skipped columns so unrelated-column NaNs do not
  fail closed while relevant-column NaNs still fail closed.
- Required `GPR_MPMATH_PYTHON` without silent fallback in
  `BorderedCertificateEnvelope.h` and launched it via `runExecutable` using the
  `test_env` mpmath interpreter.
