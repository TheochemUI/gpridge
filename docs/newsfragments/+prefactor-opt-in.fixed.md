Search harmonic prefactors are now opt-in. Explicit requests retain their
results and report failures; enabled prefactors add about 2x geometric-mean wall
time and up to about 12x on individual systems without adding oracle calls.
Refined uncertainty sums the independent diagonal curvature variances of
the modes, each weighted by 1/(2 lambda)^2. The full quadratic form of
those modes is not used, which avoids quadratic temporary storage.
