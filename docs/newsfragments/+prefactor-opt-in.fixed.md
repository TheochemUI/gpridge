Search harmonic prefactors are now opt-in. Explicit requests retain their
results and report failures; enabled prefactors add about 2x geometric-mean wall
time and up to about 12x on individual systems without adding oracle calls.
Refined uncertainty now combines independent diagonal mode variances rather
than the previous correlated full-covariance estimate, avoiding quadratic
temporary storage.
