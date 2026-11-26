The conditioning-aware allowance for a negative stable Schur complement now
reaches the full joint ScaLAPACK covariance, resident Kokkos factors, the
resident device posterior and the local GP. They used a fixed four-ulp
allowance and raised `StableVarianceError` on a valid ill-conditioned case
that the host path accepts. The joint covariance and the diagonal-only path
share one helper, `requireStableSchurDiagonal`. A Kokkos factor reduces
`||L||_F` on the device and estimates `||L^-1||_1` with its own forward and
backward solves, so no host copy is read. A Schur complement that is negative
by more than the bound, or not finite, still raises. The maintainer notes now
state that stable mode is process-global.
A bound of one or more is now treated as no certified digit, and an allowance
of one or more no longer clamps a negative value to zero. The conditional
posterior's `predictVariance` takes the plain subtraction with stable mode
off, as `predictCovariance` does, and the active and local posteriors pass
their factor's allowance instead of the fixed one. `ExactSum.h` no longer
warns under `-Wpedantic`.
