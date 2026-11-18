Added `gpr_model_predict_energy_variance_interval` and its extent-checked
variant (C ABI 1.14, Fortran `GPR_C_ABI_MINOR = 14`) backed by
`StableBasisND::noisyBorderedVarianceIntervals`, returning two-sided
outward-rounded variational/residual enclosures `[lower, upper]` for the
HS-SVD MAP energy variance when `M = K + sigma2 I` is certified positive
definite (`mu_min = sigma2 + lambda_min_cert - eps_K > 0`). Only exact-kernel
factorizations using the requested noise unchanged are supported; other paths
return `GPR_ERR_UNSUPPORTED`, while failure to certify `M` returns
`GPR_ERR_CHOLESKY`. The lower endpoint is not clipped at zero, and posterior
covariance paths preserve their computed signed roundoff.
