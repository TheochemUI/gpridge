With rgmin, a `gpr_model_rows_agree_checked` call whose energies cannot be
judged (`GPR_ROWS_UNMEASURABLE`) leaves the optimizer's curvature record
alone. The record used to be dropped as soon as the forces of the rows
contradicted the posterior, before the energies were judged.
