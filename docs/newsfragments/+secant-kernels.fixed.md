Concurrent Bofill updates share an immutable rgsaddle ABI check.
Broyden-Fletcher-Goldfarb-Shanno (BFGS), SR1, and Bofill use the same
row-major buffer conversion and leave the Hessian unchanged on a refused
or nonfinite update.
