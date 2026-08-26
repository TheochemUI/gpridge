Dest production L-BFGS (`DestLbfgsEngine`) takes
`GlobalLBFGSOptions` from `gpNEB()` so `lbfgs_angle_reset` and
`lbfgs_distance_reset` clear dest history and fall back to a host
force step, matching `InternalLbfgsEngine`.
