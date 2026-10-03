`--hyperparameter-objective` named on the command line now survives the
model profile. The classic profiles (`gprd_zbl`, `chemgp`) reset the
objective to NLML inside `setModelProfile`, so every `gprn` run with
`--gp-model-profile gprd_zbl --hyperparameter-objective loo` silently fitted
NLML (with a learned noise and the exact-curvature SCG) while reporting LOO.
`GPNEBConfig::hyperparameter_objective_explicit` records the request,
`applyConfigToGP` re-applies it after the profile, and the run log states the
effective objective and where it came from.
