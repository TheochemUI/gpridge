The bordered eps_K and certificate-gap tests no longer pin values derived
again by `tests/gpr/ml/gp/BorderedEpsKReference.h`, which repeated the
production derivation step by step with the library's own directed-rounding
helpers and so could not catch an error shared with it. They check bounds
that follow from the stored kernel alone (`BorderedCertificateEnvelope.h`):
the gap is at least the assembly error less lambda_min of the kernel's exact
symmetric part from an 80-digit mpmath spectrum, which soundness requires,
and at most the resolution of the binary64 eigensolver above it. The Gram
residual and latent training-row bounds are checked against their formulas
evaluated in binary128, and the reported gap is checked to be the same at
every noise level.
