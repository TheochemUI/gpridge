The C API now exposes the HS-SVD stable-basis posterior solver through
`gpr_model_set_hssvd_backend` and `gpr_model_get_hssvd_backend`. It defaults
to enabled and can be disabled to compare the Cholesky backend.
