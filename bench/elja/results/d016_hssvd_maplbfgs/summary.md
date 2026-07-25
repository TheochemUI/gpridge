# gpr_optim bench summary

Baseline config for ratios: `map_scg`

## d016

| ranks | config | status | wall (s) | accurate (s) | gp opt (s) | gp pred (s) | trials | evals | accurate calls | endpoint (eV) | vs baseline |
|-------|--------|--------|---------:|-------------:|-----------:|------------:|-------:|------:|---------------:|--------------:|------------:|
| 1 | `map_lbfgs_hssvd_preemd` | 3/3 accepted | 6.317 +/- 0.385 | 2.782 | 3.490 | 0.007 | 3 | 23.0 | 26.0 | -7.18349 | NA |
| 1 | `map_lbfgs_hssvd_rrr` | 0/3 accepted, 3 screened: outer_iters=13 exceeds max_outer_iters=12 | NA | NA | NA | NA | 3 | NA | NA | NA | NA |
| 1 | `map_lbfgs_hssvd_rrr_no_imspe_probe` | 0/3 accepted, 3 screened: outer_iters=13 exceeds max_outer_iters=12 | NA | NA | NA | NA | 3 | NA | NA | NA | NA |
| 1 | `map_lbfgs_hssvd_rrr_preemd` | 3/3 accepted | 4.916 +/- 0.013 | 2.691 | 2.183 | 0.007 | 3 | 23.0 | 26.0 | -7.18349 | NA |
| 1 | `map_lbfgs_hssvd_rrr_preemd_localactive10` | 0/3 accepted, 3 screened: outer_iters=13 exceeds max_outer_iters=12 | NA | NA | NA | NA | 3 | NA | NA | NA | NA |
| 1 | `map_lbfgs_hssvd_rrr_preemd_nm` | 3/3 accepted | 4.906 +/- 0.018 | 2.689 | 2.174 | 0.007 | 3 | 23.0 | 26.0 | -7.18349 | NA |
| 1 | `map_lbfgs_hssvd_rrr_preemd_profile` | 3/3 accepted | 5.677 +/- 0.059 | 2.711 | 2.922 | 0.008 | 3 | 23.0 | 26.0 | -7.18349 | NA |
| 1 | `map_lbfgs_hssvd_rrr_preemd_stable_obj` | 0/3 accepted, 3 screened: outer_iters=13 exceeds max_outer_iters=12 | NA | NA | NA | NA | 3 | NA | NA | NA | NA |
| 1 | `map_lbfgs_hssvd_rrr_preemd_tshift_auto` | 3/3 accepted | 6.326 +/- 0.012 | 2.684 | 2.598 | 0.007 | 3 | 23.0 | 26.0 | -7.18349 | NA |
| 1 | `map_lbfgs_hssvd_rrr_struct_imspe` | 0/3 accepted, 3 screened: outer_iters=13 exceeds max_outer_iters=12 | NA | NA | NA | NA | 3 | NA | NA | NA | NA |
| 1 | `map_scg_hssvd_rrr` | 0/3 accepted, 3 screened: outer_iters=13 exceeds max_outer_iters=12 | NA | NA | NA | NA | 3 | NA | NA | NA | NA |
