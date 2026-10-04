Dest L-BFGS (`DestLbfgsEngine`) applies `lbfgs_auto_scale` and
`lbfgs_finite_difference` the same way `InternalLbfgsEngine` does:
the first dest step probes a host H0 along the force, and a dest-
admissible pair updates that host H0 from the last curvature pair.
