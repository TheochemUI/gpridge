The thread guard restores the caller's Eigen and BLAS thread counts across
endpoint checks and parallel local kernels on normal return and exceptions.
Each overlapping scope keeps products single-threaded until the last active
call finishes.
