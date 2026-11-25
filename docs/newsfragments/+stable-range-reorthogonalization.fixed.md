The stable range posterior variance of the HS-SVD basis,
`StableBasisND::stableRangePosteriorDiagonal`, now reorthogonalizes the
projection of the cross covariance onto the retained basis with a second
classical Gram-Schmidt pass, as the other stable variance reductions already
did. A single `Psi^T k` left an error of the size of the basis's loss of
orthogonality in the eigenmode coordinates, which a nearly resolved
unresolved tail turned into a relative variance error many orders above
rounding. A test now compares it with an 80-digit QR projection on a basis
with `1e-4` loss of orthogonality, where one pass misses by 7 to 20 percent.
