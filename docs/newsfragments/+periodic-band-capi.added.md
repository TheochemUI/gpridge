The periodic local band runs from C and Fortran.
`gpr_neb_search_periodic` and `gpr_neb_search_periodic_potential` take the same handle as the other band entries, `gpr_periodic_band_config_defaults` is the `GPLocalBand` record (uniform springs, a linear path, the whole band under the force tolerance), and the local knobs stay on `gpr_local_band_config_t`.
The search does not certify; `gpr_neb_request_index_certificate` does, and the report's `certified`, `index` and `n_certificate_calls` record it.
On the Pt(111) heptamer pair the C and Fortran bands match the Python path.
