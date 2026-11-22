`gpr_model_train_warm_checked` returns `GPR_ERR_OPTIMIZER` when the fit stops on
its wall-clock limit before it rebuilds the posterior, where it used to return
success, replace the model's rows and reset the evidence budget of
`gpr_model_rows_agree_checked` while the posterior still described the old
rows. A refit that the limit stops now gives back the hyperparameters and
output coordinates of the last fit and reconditions the posterior on the rows it
had, and the model keeps its rows and its evidence. The ABI 1.18 entry of the C
API reference states that the minor number is the header's
`GPR_C_ABI_MINOR`, where it called the number provisional.
