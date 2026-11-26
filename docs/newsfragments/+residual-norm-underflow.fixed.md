The Gram, symmetry, eigen and QR residual bounds of the bordered variance
certificate scale their Frobenius norms by a power of two when an entry lies
outside [2^-450, 2^450], in the manner of LAPACK `dnrm2`. A double-double
working type has the binary64 exponent range, so a nonzero residual with
entries near 1e-200 used to square to zero and bound to exactly 0. Entries too
small to square are covered by an explicit absolute term, and a bound that
lands below the normal range when it is scaled back is pushed outward, so the
bound stays above the exact norm and is positive for any nonzero residual.
Residuals with every entry inside that range keep the previous bound bit for
bit.
