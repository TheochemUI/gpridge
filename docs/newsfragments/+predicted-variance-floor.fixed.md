Predicted variance on the HS-SVD paths is again never negative, without a
silent clamp. A negative computed Schur diagonal is replaced by the smallest
nonnegative value of the outward-rounded bordered enclosure of the same
quantity: 0 where the enclosure contains zero (counted as floored), and its
lower endpoint where it lies entirely above 0, since binary64 cancellation
then fell below a true value the enclosure proves positive (counted as
raised). Where the enclosure lies entirely below 0 the entry is `+inf` and
counted as proven negative, and where no enclosure exists (design-only
factorization or an uncertified `M`) it is `+inf` and counted as uncertified.
A NaN or `-inf` entry is `+inf` and counted as uncertified.
`StableBasisND::schurFloorTotals()` reports the four counts. The latent
variance of a training row is floored against a rounding-error bound that
counts the whole operation depth of the term; a NaN latent value or a NaN,
infinite or negative bound is `+inf` and uncertified. On the paths that use
it the latent formula runs before the floor, which skips the channels it
replaced. The local HS-SVD posterior covariance takes the same certified
floor. Posterior covariance diagonals take the same floor, and off-diagonal
entries keep their computed signed roundoff.
