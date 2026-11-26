With `--stable-posterior-variance` on a ScaLAPACK or SLATE build, a stable
variance that one rank refuses while it sums its Laplace factors no longer
leaves the other ranks waiting in the collective. The refusing rank marks the
sum invalid, every rank completes the collective, and every rank then raises
the same `StableVarianceError`. A two-rank test covers the covariance, the
integrated functional and the per-factor moments.
