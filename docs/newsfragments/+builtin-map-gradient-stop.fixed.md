Builtin maximum a posteriori L-BFGS stops on the same Euclidean gradient tolerance as rgmin.
On a bound, an outward component is set to zero before that norm is taken.
The trial point is clamped onto the bounds, and the quasi-Newton step uses only the free variables.
The first trial moves unit length until a correction pair sets the spectral scale, as in L-BFGS-B.
Scaling the objective by a positive constant leaves the iterates unchanged.
The line search is nonmonotone Armijo (Grippo, Lampariello and Lucidi 1986) against the largest of the last 10 values.
A rejected step is halved.
If a curvature step never decreases the objective, the search starts again from the step it shortened.
A correction pair is kept only when its curvature passes the L-BFGS-B test against the first-order decrease.
A pair that fails is skipped, and the stored pairs stay.
Every exit returns the latest point whose value is within tolerance_func of the lowest value seen.
A gradient or step stop is reported as converged even when the point returned is an earlier iterate.
A zero iteration limit means a budget of 200 times the parameter count, the default of SciPy's quasi-Newton method.
Reaching the iteration budget sets the fit as failed and drops the inverse-Hessian cache.
Builtin scaled conjugate gradient retries with that L-BFGS, and a stall is remembered for the next fit.
A build without rgmin reports the substitution once, through the log.
