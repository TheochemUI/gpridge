Dest FIRE (`DestFireEngine`) applies a host-zero step when
`max_move` is non-positive or non-finite, matching
`limitBandMotion`, instead of taking the unclipped dest FIRE2
displacement. Production gpNEB stays dest L-BFGS when `USE_RGMIN`.
