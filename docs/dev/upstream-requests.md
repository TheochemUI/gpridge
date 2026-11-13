# Upstream requests

These are algorithms the search would call through a library's public API.
They are not reimplemented here.

## rgmin

Hamiltonian Monte Carlo on the log hyperparameters. The marginal estimator
uses the in-tree slice sampler (16 retained draws, 4 burn-in) because the
rgmin method list exposed to `--hyperparameter-mode rgmin:<method>` is
L-BFGS, BFGS, SR1, SR2, steepest descent, Adam, Barzilai–Borwein, FIRE,
FIRE2, dogleg, and the nonlinear conjugate-gradient family. A sampler in
rgmin could replace that slice loop and drive the same log-posterior the
hyperparameter objective already evaluates.
