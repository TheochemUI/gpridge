`--linalg-threads` now reaches the team Cholesky, triangular solve and Gram product of the Eigen backend.
They ran on the calling thread at every thread count, so their walls did not move between one and eight threads.
The threads take whole blocks of Eigen's own blocking, so factors, solves and trajectories keep the bits of the one-thread run.
