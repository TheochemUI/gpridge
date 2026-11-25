Added opt-in BFGS, SR1, and Bofill Hessian estimates from consecutive true
force evaluations. gprn and gprd can check GP directional curvature, use the
secant as a quadratic GP mean, and seed band, dimer, and P-RFO curvature. The
force-call summary always prints the secant counters. All of these paths
remain off by default.
