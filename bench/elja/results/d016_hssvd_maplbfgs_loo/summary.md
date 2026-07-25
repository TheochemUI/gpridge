# gpr_optim bench summary

Baseline config for ratios: `map_scg`

## d016

| ranks | config | status | wall (s) | accurate (s) | gp opt (s) | gp pred (s) | trials | evals | accurate calls | endpoint (eV) | vs baseline |
|-------|--------|--------|---------:|-------------:|-----------:|------------:|-------:|------:|---------------:|--------------:|------------:|
| 1 | `map_lbfgs_hssvd_rrr_preemd` | 3/3 accepted | 5.016 +/- 0.017 | 2.642 | 2.330 | 0.007 | 3 | 23.0 | 26.0 | -7.18349 | NA |
| 1 | `map_lbfgs_hssvd_rrr_preemd_loo` | 0/3 accepted, 3 screened: outer_iters=13 exceeds max_outer_iters=12 | NA | NA | NA | NA | 3 | NA | NA | NA | NA |
