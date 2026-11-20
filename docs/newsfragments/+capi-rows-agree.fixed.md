`gpr_model_rows_agree_checked` and `gpr_model_train_warm_checked` refuse a
NULL or destroyed model with `GPR_ERR_NULL_HANDLE` before they examine any
buffer, and the warm refit, like the judgement, refuses non-finite positions,
energies and gradients with `GPR_ERR_INVALID_ARG` (`InvalidArgumentError` in
Python) and leaves the model as it was. With rgmin, a judgement whose rows add
no evidence leaves the optimizer's curvature record alone, even on a budget
that is already spent. The Fortran `GPModel%rows_agree` leaves `verdict` and `evidence_nats`
unwritten when the call is refused, where it used to overwrite the verdict
with an undefined value, and `rows_agree` and `train_warm` stop with the
library's message when a failure has no `ierr` to report it to.
