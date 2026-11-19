Predicted variance on the HS-SVD paths is again never negative, without a
silent clamp. A negative computed Schur diagonal is set to 0 only where the
outward-rounded bordered enclosure of the same quantity contains zero. Where
the enclosure lies entirely below 0 the entry is `+inf` and counted as proven
negative, where it lies entirely above 0 the entry is left as computed and
counted as passed through, and where no enclosure exists (design-only
factorization or an uncertified `M`) it is `+inf` and counted as uncertified.
`StableBasisND::schurFloorTotals()` reports the four counts. The latent
variance of a training row is floored against a rounding-error bound that
counts the whole operation depth of the term, and on the paths that use it
the latent formula runs before the floor, which skips the channels it
replaced. The local HS-SVD posterior covariance takes the same certified
floor. Posterior covariance diagonals take the same floor, and off-diagonal
entries keep their computed signed roundoff.
