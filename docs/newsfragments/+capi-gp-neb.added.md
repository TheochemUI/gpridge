C ABI 1.2: `gpr_neb_search_gp` and `gpr_neb_search_gp_potential` run the
GP-OIE and GP-AIE NEB modes from C with an atoms handle and GP settings,
`gpr_ocineb_search` adds the climbing-image dimer bursts
(`gpr_ocineb_config_t`), and `gpr_neb_result_report` fills a versioned
`gpr_neb_report_t` from any NEB result. The Fortran module binds them,
`gpr_atoms_create` (frozen atoms, types, atomic numbers), the full and
batch GP predictions, `gpr_neb_search_potential`, the status and
introspection calls. The suite checks the Fortran `bind(C)` layouts against
the C structs and builds the examples against the installed
`gpr_optim.pc`.
