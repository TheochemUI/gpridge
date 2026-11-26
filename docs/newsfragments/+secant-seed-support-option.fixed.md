Seeding a model Hessian from a secant now takes the measured-step restriction
as an explicit `SecantSeedSupport` option at each call site. The default and
the dimer walk seed from the whole secant Hessian as before, and the
surrogate-index probe asks for the measured-step projection.
