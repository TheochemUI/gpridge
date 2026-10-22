Periodic GP-NEB reuses pair derivatives when assembling hyperparameter
curvature, avoiding repeated reconstruction of coordinate-channel blocks.
MPI ranks own distinct tiles and replicate their values without floating-point
reduction, preserving the arithmetic of the single-rank calculation.
