The StdPar backend checks factor and right-hand side dimensions before
calling BLAS, and reports a failed LAPACK inverse. The local dense backends
reject singular or nonfinite Cholesky pivots before computing an inverse or
a log determinant.
