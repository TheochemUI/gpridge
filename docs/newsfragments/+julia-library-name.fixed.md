Ten Julia functions stopped with a `MethodError` at every call since 2.3.0:
`build_report`, `tile_threads`, `set_tile_threads`, `model_fit_kept`,
`potential_from_name`, `minimize_potential`, `neb_request_rgmin_method`,
`neb_request_restart`, `set_prior_mean_potential` and
`model_set_prior_mean_potential`. The last two are now exported as well.
