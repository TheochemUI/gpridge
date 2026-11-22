The C API (C ABI 1.18) can now judge measured rows against a trained model before they are
appended (`gpr_model_rows_agree_checked`) and refit from the fitted
hyperparameters instead of the data-derived defaults
(`gpr_model_train_warm_checked`). The judgement extends the dimer's one-nat
evidence criterion to the energy and keeps the evidence in the model, so rows
judged one call at a time spend the same budget as one batch until the next
fit resets it; forces alone are never judged. The evidence is a refit
heuristic that bounds no action or rate. Together with
`gpr_model_append_fixed_checked`, a client refits only when the posterior
contradicts its new rows. The C++ wrapper, the Fortran `GPModel`, the Rust
crate, the R and Julia packages and the Python `GaussianProcessRegression` and
`GaussianProcess` classes expose both calls.
