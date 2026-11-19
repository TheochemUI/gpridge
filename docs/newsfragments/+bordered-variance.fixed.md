Added `gpr_model_predict_energy_variance_interval` and its extent-checked
variant (C ABI 1.14, Fortran `GPR_C_ABI_MINOR = 14`) backed by
`StableBasisND::noisyBorderedVarianceIntervals`, returning two-sided
outward-rounded variational/residual enclosures `[lower, upper]` for the
HS-SVD MAP energy variance when `M = K + sigma2 I` is certified positive
definite (`mu_min = sigma2 + lambda_min_cert - eps_K > 0`). Only exact-kernel
factorizations are supported; other paths return `GPR_ERR_UNSUPPORTED`, while
failure to certify `M` returns `GPR_ERR_CHOLESKY`. The noise is the model's
likelihood variance plus jitter floored by the condition floor the trained
mean, log-determinant and LOO routes use, so a noise below that floor, such as
the exact 0 of an analytic oracle, is the posterior the model trained on.
Both endpoints are that posterior: the noise is not replaced by a larger
certificate noise, which would invalidate the lower endpoint. Where `long
double` is binary64 the factor runs in double-double arithmetic; a platform
without IEEE binary64 reports `certified = 0`. The variance interval clamps
a negative lower endpoint to zero when the upper endpoint is nonnegative, and
refuses the interval when the upper endpoint is negative.
`BorderedSchurSign::PreserveSigned` opts into the signed Schur value.
Posterior covariance paths keep their computed signed roundoff.
