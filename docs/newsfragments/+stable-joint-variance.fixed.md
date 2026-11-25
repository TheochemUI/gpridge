The opt-in `--stable-posterior-variance` path now stabilizes the joint
HS-SVD energy and derivative variance with a compensated reduction of the
same prior-minus-range quadratic the unstabilized path uses. A negative
stable variance is clamped to zero only when it is at least
`-4 * eps * sigma2`, where `eps` is machine epsilon and `sigma2` is the
variance of the cancelled diagonal. A larger negative value, and any NaN
or infinity, is reported through the existing error path.
