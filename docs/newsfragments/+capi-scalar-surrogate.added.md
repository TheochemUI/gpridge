C ABI 1.26 adds the scalar surrogate and the parameter search. A `gpr_sgp_t`
(`gpr_sgp_create`, `gpr_sgp_destroy`, `gpr_sgp_n_observations`,
`gpr_sgp_set_kernel`, `gpr_sgp_set_mean_basis`,
`gpr_sgp_set_hyperparameters_checked`, `gpr_sgp_get_hyperparameters_checked`,
`gpr_sgp_observe_checked`, `gpr_sgp_fit_checked`, `gpr_sgp_predict_checked`)
observes rows with one noise variance each, fits its hyperparameters by
marginal likelihood and predicts the mean with the latent or the noisy
standard deviation. A `gpr_psearch_t` (`gpr_psearch_create`,
`gpr_psearch_destroy`, `gpr_psearch_set_allowed_values_checked`,
`gpr_psearch_observe_checked`, `gpr_psearch_propose_checked`,
`gpr_psearch_best_checked`) proposes batches over linear, logarithmic, integer
and listed axes, with optional constraint values and a noise-aware incumbent.
The Python package exposes them as `gpr_optim.ScalarSurrogate`,
`gpr_optim.ParameterSearch` and `gpr_optim.PsearchAxis`; the C++ wrapper, the
Fortran module, the Rust crate and the R and Julia packages bind the same
functions.
