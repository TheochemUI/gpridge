The C dimer search runs from `gpr_dimer_config_defaults()`. The default
initial rotation tolerance was 5, outside the accepted (0, pi) radians, and
every search was refused; it is 0.0873 (5 degrees). The search evaluates the
starting midpoint instead of reading it as a measured stationary point with
zero energy and force, takes the reference positions from `R_init` when the
atoms descriptor has none, and fills the moving and frozen atom sets the
dimer checks. A NEB search that throws no longer leaks its result.
