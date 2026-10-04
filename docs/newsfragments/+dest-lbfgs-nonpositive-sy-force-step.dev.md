Dest L-BFGS (`DestLbfgsEngine`) forgets dest pairs on a non-positive
host `s.y` and takes the same `limitMotion(1000.0 * force, max_move)`
force step as `InternalLbfgsEngine`, so dest production does not keep a
stale two-loop after a curvature reject.
