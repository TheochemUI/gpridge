`gpr::capi::Model::lengthscales` calls `gpr_model_get_lengthscales` when the model reports no length scales. An uninitialised model throws `GPR_ERR_INVALID_ARG`.
