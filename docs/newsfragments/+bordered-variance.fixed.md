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
the exact 0 of an analytic oracle, is the posterior the model trained on. When
the floored noise leaves `mu_min` below `eps_K`, the noise is raised to
`2 eps_K - lambda_min_cert`, which is derived from the same factor; the upper
endpoint still bounds the variance at the floored noise because the posterior
variance is nondecreasing in the noise. The lower endpoint is not clipped at
zero, and posterior covariance paths preserve their computed signed roundoff.
