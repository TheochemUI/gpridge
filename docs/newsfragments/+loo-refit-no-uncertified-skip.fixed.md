The objective-stationarity refit skip and the capped (3-iteration) warm
start are now used only for an objective with a cached curvature model,
which is NLML (exact Hessian or HS-SVD Barzilai-Borwein scale after a full
fit). LOO and LOCAL_LOO cache none: the one-probe secant that stood in for a
Newton step measures curvature along the gradient only and held the
collapsed length-scale seed (0.005) for a whole Baker 01_hcn run, and the
3-iteration warm start then crept from that seed (142 oracle calls against
49). LOO refits now run the full SCG every time the session asks for a
refit.
