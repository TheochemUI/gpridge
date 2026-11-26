Search harmonic prefactors are now opt-in. Explicit requests retain their
results and report failures; enabled prefactors add about 2x geometric-mean wall
time and up to about 12x on individual systems without adding oracle calls.
Refined uncertainty (`ln_sum_std`) is the root-sum-square, over the positive
modes with a component outside the measured directions, of
`sqrt(var)/(2 lambda)`, using each mode's diagonal curvature variance rather
than the full cross-mode covariance quadratic form, which avoids quadratic
temporary storage.
