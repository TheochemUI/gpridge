Certify unit leave-one-out variance calibration from the Cholesky diagonal when
the score bound is conclusive. This avoids a full triangular inverse on Eigen,
ScaLAPACK, and SLATE; other cases retain the exact precision calculation.
