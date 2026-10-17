The Fortran module binds the NEB, dimer and minimizer searches
(`gpr_neb_search`, `gpr_dimer_search`, `gpr_minimize`) with `bind(C)`
callback interfaces, `DimerConfig` and `DimerReport` types, and
`stat`/`errmsg` arguments in the style of the intrinsic statements, together
with the runtime configuration calls and `gpr_check_abi`.
