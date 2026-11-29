`gpr::bo::fitScalarHyperparameters` maximizes the log marginal likelihood of
the scalar GP over one length scale per axis, the signal variance and, when
the rows carry no noise variance of their own, the noise variance. It runs
the rgmin L-BFGS solver from several starts inside a box, with the analytic
gradient of `scalarLogMarginalLikelihood`. The new `gpr::bo::ScalarSurrogate`
holds a scalar GP whose radial shape (`RadialKind`), hyperparameters and mean
basis are run-time values, and `optimizeHyperparameters()` fits them.
`ScalarGaussianProcess::logMarginalLikelihood()` reports the value at the last
fit.
