`model_lengthscales` in the R and Julia bindings calls `gpr_model_get_lengthscales` when the model reports no length scales. An uninitialised model raises `GPR_ERR_INVALID_ARG`.
