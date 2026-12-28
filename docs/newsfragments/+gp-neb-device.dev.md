The C and Fortran GP-NEB checks require the same oracle counts on
cuSOLVER, Eigen, Kokkos, and ScaLAPACK. A `gp_oie` run takes 13 calls, and
an `ocineb` run takes 18 calls including the three calls in its dimer burst.
