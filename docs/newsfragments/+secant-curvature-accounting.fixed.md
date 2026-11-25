True-force secant curvature now counts each measurement once and keeps its
reference consistent. A dimer midpoint supplied by the caller, a staged or
harvested band row and a per-image secant stream no longer add a second pair
to the counters. A refused or energy-less pair no longer replaces the
reference energy of the quadratic mean, and the quadratic mean now enters the
mean Hessian on the prepared and active-posterior paths. The span test for a
negative secant mode uses an orthonormal basis of unit step directions with a
unitless tolerance, keeps the current direction (normalised) when the mode is
unresolved or no pair has been accepted, and the BFGS curvature floor scales
with the gradient change and step it judges. Leasing a GP's quadratic prior
keeps its use counter.
