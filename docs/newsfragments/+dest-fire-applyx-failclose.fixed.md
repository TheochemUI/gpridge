Dest FIRE `applyX` fail-closes when host `stepPositions` returns a
non-finite or size-mismatched trial, and restores the pre-apply
snapshot when `refresh(false)` is false. Production gpNEB stays dest
L-BFGS when `USE_RGMIN`.
