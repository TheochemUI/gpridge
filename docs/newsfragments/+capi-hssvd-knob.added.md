The C API now exposes the HS-SVD stable-basis posterior solver through
`gpr_model_set_hssvd_backend` and `gpr_model_get_hssvd_backend`. Both take
`GPR_HSSVD_BACKEND_DEFAULT` (0, the library HS-SVD default),
`GPR_HSSVD_BACKEND_HSSVD` (1) and `GPR_HSSVD_BACKEND_CHOLESKY` (2). The
setter rejects any other value. A zero-initialized `gpr_model_config_t`
keeps the default. GP-NEB and OCINEB honor the same choice.
