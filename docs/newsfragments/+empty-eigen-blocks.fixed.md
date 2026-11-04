Code that works on an empty Eigen matrix no longer offsets the null data pointer of that matrix or forms a reference from it.
Such a matrix can come from a reflected path whose gauge has no constraints, a harmonic path correction without constraint columns or an affine Gaussian jet of rank 0.
It can also come from the curvature basis of a single atom or from a Cholesky solve with an empty right-hand side.
UndefinedBehaviorSanitizer reported each case.
