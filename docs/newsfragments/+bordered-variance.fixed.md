Added `gpr_model_predict_energy_variance_interval` (C ABI 1.13, Fortran
`GPR_C_ABI_MINOR = 13`) backed by `StableBasisND::noisyBorderedVarianceIntervals`,
returning two-sided outward-rounded variational/residual enclosures
`[lower, upper]` for the HS-SVD MAP energy variance when `M = K + sigma2 I` is
certified positive definite (`mu_min = sigma2 + lambda_min_cert - eps_K > 0`).
Non-HS-SVD or non-MAP models return `GPR_ERR_UNSUPPORTED` rather than a
degenerate `[v, v]` fallback, and uncertified `M` throws `BorderedVarianceError`
(`GPR_ERR_INVALID_ARG` in C). Existing point-variance gates
(`tryGateEnergyVariance` and `calculateVarianceHssvd`) retain the `K_r`
condition-floored model and training-row latent handling without `0.0` clamping
so NEB/OCINEB acquisition, mean, and joint covariance describe the same
posterior.
