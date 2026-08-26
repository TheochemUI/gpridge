Dest L-BFGS (`DestLbfgsEngine`) now receives `GlobalLBFGSOptions` from
production `gpNEB()`, so `lbfgs_angle_reset` and `lbfgs_distance_reset`
clear dest history and fall back to the host H0 force step.
