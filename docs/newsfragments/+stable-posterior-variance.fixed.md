Added opt-in stable posterior variances, enabled with
`--stable-posterior-variance` on `gprd` and `gprn` or with
`[uncertainty] stable_posterior_variance = true` (Cap'n Proto field
`Uncertainty.stablePosteriorVariance`, schema version 6). Dense Cholesky
energy, derivative, and directional variances use the bordered Cholesky
pivot reduced in one exact sum. HS-SVD variances, joint covariances, and
linear actions use nonnegative eigenmode sums at a variance noise floor of
`eps * s2_max`, which does not grow with the number of training observations.
A stable variance below zero by at most four signal ulps is clamped to zero;
a larger negative value, a NaN or infinity, or a stable reduction that cannot
run raises `StableVarianceError` instead of reporting the prior or an
infinite variance. Default behaviour is unchanged when the option is off.
