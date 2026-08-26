Dest L-BFGS (`DestLbfgsEngine`) fail-closes when host `stepPositions`
returns a size-mismatched or non-finite retract and does not plant
that vector, including the iteration-0 auto-scale finite-difference
probe. Production gpNEB stays dest L-BFGS when `USE_RGMIN`.
