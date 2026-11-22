Every setter on `GaussianProcessRegression`, the C API (`gpr_model_set_sigma2`,
`gpr_model_set_lengthscales`, `gpr_model_set_magn_sigma2`, and
`gpr_model_set_rff_features`), and the Fortran and Python wrappers that alters
posterior hyperparameters, likelihood noise, training data, prior mean, or prior
weighting now invalidates the tracked posterior-state stamp and resets
accumulated `rows_agree` evidence before combining rows. Previously, mutating
the posterior through a setter left the prior evidence total in place, allowing
`rows_agree` to mix evidence across two distinct posterior states while leaving
fixed-hyperparameter appends (`append_fixed`), wall-clock deadline updates, and
refused warm refits (`train_warm`) with their evidence intact.
