The Fortran `get_rff_selection` wrapper now clears its output on failure and
stops with the C API error instead of leaving stale selection data visible.
