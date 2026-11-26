The bordered variance certificate bounds the rounding of its formed factor
`B = D V sqrt(Lambda)` when entries of `B` fall below the range where the
working type is accurate to its unit roundoff (2^-968 for double-double, the
smallest normal for long double). The relative `gamma_3` model alone gave
`bb ||B||_F^2`, which is 0 when the squares underflow, while each such entry
can be off by a subnormal step. Those entries now add an absolute allowance
`H`, and the bound becomes `bb (N + H)^2 + H (2N + 3H)` with `N` a scaled
upper bound on `||B||_F`, which the QR term of eps_K uses as well. A factor
with no entry near underflow keeps the previous bound bit for bit.
