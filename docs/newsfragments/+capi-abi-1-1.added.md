C ABI 1.1, additions only: `GPR_ABI_CHECK()`, `gpr_abi_version`,
`gpr_last_status`, `gpr_last_error_copy` and `gpr_status_name`; the status
codes `GPR_ERR_SIZE_LIMIT`, `GPR_ERR_ORACLE`, `GPR_ERR_UNSUPPORTED` and
`GPR_ERR_ABI`; `gpr_set_linalg_mode`, `gpr_set_linalg_threads`,
`gpr_set_training_product` and `gpr_check_model_package` for the
`--linalg-mode`, `--linalg-threads` and `--training-product-library` options
and the model package ISA check; `gpr_dimer_search_report` with the
convergence flag, stop reason and zero level of a dimer search;
`gpr_neb_result_convergence_status`; `gpr_potential_from_force`. A
`gpr_optim.pc` pkg-config file is installed, and `abi/gpr_optim_c.symbols`
records the exported functions.
