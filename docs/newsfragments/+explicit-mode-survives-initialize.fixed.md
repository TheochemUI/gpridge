A hyperparameter optimization mode set explicitly on `GaussianProcessRegression` survives `initialize()`. In 0.3.0 `initialize()` re-derived the mode from the profile string and reset it.
