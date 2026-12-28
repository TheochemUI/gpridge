The StdPar backend shares the host factorization, solves and inverse
with Eigen. TBB still schedules independent kernel blocks. This keeps
OpenBLAS CPU dispatch from changing the covariance arithmetic.
