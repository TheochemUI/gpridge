An SCG warm start whose amplitude sits above the MAP log-amplitude barrier (the
ceiling follows the signal-variance anchor of the rows being fitted, so a theta
fitted on another row set can land outside it) is now reported by the
optimizer (`warmStartInfeasible`, read through
`GaussianProcessRegression::lastWarmStartInfeasible`). Previously every trial
step crossed the barrier, lambda climbed to its limit and the fit never moved;
the index-certificate escape dimer sat 181 phases on one such theta in its unit
test. The dimer re-seeds an attached model's hyperparameters from its own rows
when its warm refit reports this, and warm-starts otherwise.
