The spectral instanton Newton on the Sexpat
surrogate takes its residual from the true force.
A step is kept only when the true Galerkin
residual falls.
The Hill grid is four times the path degree
at every mode count.
The Sexpat factor is reused when the training
geometries do not change.
The nugget is a sufficient shift at unit
roundoff 2^-53.
The Hessian step uses the tblite gradient
check of 1e-6 Eh/Bohr.
The force gate divides the residual tolerance
by the 1-norm of the quadrature weights.
The Hill section and its grid double until
the tail of ln kappa is under 1e-7.
