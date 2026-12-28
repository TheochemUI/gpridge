Endpoint checks and parallel local kernels restore the caller's Eigen
and BLAS thread counts on return and on exceptions. Overlapping calls
keep products single-threaded until the last call finishes.
