`default_parameters()` carries the dimer settings `gprd` runs with (separation,
rotation and translation methods, tolerances, phase limits) instead of zeros,
as its docstring always claimed, so `preset_parameters()` and a hand-built
`run_dimer` call define a dimer. The C API's `gpr_dimer_search` returns
`GPR_ERR_INVALID_ARG` for a config whose `dimer_sep` is not positive (one that
skipped `gpr_dimer_config_defaults()`) instead of running with coincident
images.
