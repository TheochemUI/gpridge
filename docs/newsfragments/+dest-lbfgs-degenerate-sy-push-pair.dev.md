Dest L-BFGS (`DestLbfgsEngine`) skips dest `push_pair` when host `s.y`
is non-finite or `|s.y| < 1e-30`, matching `GlobalLBFGSOptimizer::update`,
so dest production cannot ingest a pair whose dest rho is undefined.
