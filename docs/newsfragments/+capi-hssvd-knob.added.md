The C API now exposes the HS-SVD stable-basis posterior solver through
`gpr_model_set_hssvd_backend` and `gpr_model_get_hssvd_backend`. A
zero-initialized `gpr_model_config_t` keeps that default. Set
`use_hssvd_backend` to `GPR_HSSVD_BACKEND_OFF` to compare the Cholesky
backend. GP-NEB and OCINEB honor the same choice.
