Small Bayesian quadrature factors stay on each MPI process. A solve reuses the node's local Cholesky factor without communicating the dense matrix for every right-hand side.
