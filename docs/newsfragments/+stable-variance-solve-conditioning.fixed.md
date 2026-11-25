The stable posterior variance check no longer applies a fixed four-ulp
allowance to a Schur complement that follows a rounded triangular solve. A
valid but ill-conditioned case (Gram condition number near 9e5, exact Schur
complement one ulp of a prior near 5e9) rounds to a negative value past four
ulps and was refused with `StableVarianceError`. The allowance is now a
forward-error bound built from the Cholesky factor: `gamma_m m nu` for the
substitution and `gamma_{m+1} m^2 nu^2` for the factorization, with `nu =
||L||_F ||L^-1||_1` and `||L^-1||_1` estimated by Hager's method, evaluated
only when a negative value appears. It applies to the dense, StdPar, Kokkos,
cuSOLVER and ScaLAPACK backends and to the posterior, functional, Laplace and
conditional-posterior callers that hold the factor. A Schur complement that is
negative by more than the bound, or whose factor has no certified digit, still
raises. A device-resident Kokkos factor keeps the compensated-sum allowance
because its norm cannot be read on the host.
