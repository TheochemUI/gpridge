The band report carries `certified`, `index` and `n_certificate_calls` in the C API and the Fortran binding.
`n_certificate_calls` counts the index certificate and is not part of the search count `oracle_calls_to_convergence`.
`gpr_neb_request_index_certificate` asks the next search on the thread to run it.
