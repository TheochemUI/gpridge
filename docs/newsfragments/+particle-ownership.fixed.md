MPI ranks copy the bits of each owned Cholesky entry and particle gradient, including negative zero. A malformed particle gradient stops the fit on every rank before anyone reads it.
