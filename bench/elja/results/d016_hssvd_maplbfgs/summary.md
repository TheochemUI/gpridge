# gpr_optim bench summary

Baseline config for ratios: `map_scg`

## d016

| ranks | config | status | wall (s) | accurate (s) | gp opt (s) | gp pred (s) | trials | evals | accurate calls | endpoint (eV) | vs baseline |
|-------|--------|--------|---------:|-------------:|-----------:|------------:|-------:|------:|---------------:|--------------:|------------:|
| 1 | `map_lbfgs_hssvd_preemd` | 0/3 accepted, 3 screened: outer_iters=13 exceeds max_outer_iters=12 | NA | NA | NA | NA | 3 | NA | NA | NA | NA |
| 1 | `map_lbfgs_hssvd_rrr` | 0/3 accepted, 3 screened: outer_iters=13 exceeds max_outer_iters=12 | NA | NA | NA | NA | 3 | NA | NA | NA | NA |
| 1 | `map_lbfgs_hssvd_rrr_no_imspe_probe` | 0/3 accepted, 3 screened: outer_iters=13 exceeds max_outer_iters=12 | NA | NA | NA | NA | 3 | NA | NA | NA | NA |
| 1 | `map_lbfgs_hssvd_rrr_preemd` | 3/3 accepted | 5.512 ± 0.008 | 2.713 | 2.708 | 0.006 | 3 | 23.0 | 26.0 | -7.18349 | NA |
| 1 | `map_lbfgs_hssvd_rrr_preemd_nm` | 3/3 accepted | 16.006 ± 0.349 | 2.689 | NA | NA | 3 | 25.0 | 26.0 | -7.18349 | NA |
| 1 | `map_lbfgs_hssvd_rrr_struct_imspe` | 0/3 accepted, 3 screened: outer_iters=13 exceeds max_outer_iters=12 | NA | NA | NA | NA | 3 | NA | NA | NA | NA |
| 1 | `map_scg_hssvd_rrr` | 0/3 accepted, 3 screened: outer_iters=13 exceeds max_outer_iters=12 | NA | NA | NA | NA | 3 | NA | NA | NA | NA |
