# Active learning for the spectral instanton

The surrogate is a mirror-averaged squared exponential on inverse-distance features, the Sexpat kernel, trained on the residual of the second-order Taylor polynomial at the saddle. Its length is the maximum of the marginal likelihood under a Jeffreys prior. Its nugget is the smallest diagonal shift that puts the Gram's 2-norm condition number on η/u, with η = 10⁻⁶ the rate tolerance and u = 2⁻⁵².

A Newton step on that surrogate is not accepted as the instanton. After the surrogate residual drops, the true energy and forces are evaluated on the quadrature nodes. Beads where the posterior force uncertainty or the true-minus-surrogate force residual exceeds η are sent back to the electronic-structure Hessian. Koistinen, Maras, Vehtari and Jónsson, J. Chem. Phys. 147, 152720 (2017), acquire the single most uncertain image; a second bead is added only when its variance conditional on the beads already chosen still exceeds η. Inside one feature length of a measured Hessian, the Newton curvature is that measured Hessian.

If the true Galerkin residual is still above η, the same Newton is repeated on the true surface from the surrogate orbit, and those forces and Hessians retrain the model. The mode count doubles until two successive converged actions differ by less than η. The initial cosine amplitude is the root of the one-mode Euclidean equation along the unstable mode, not a fixed fraction of a bond length.

The electronic Hessian step is L(6u)^(1/3), with L the median nearest-neighbour distance. That is the rounding-versus-truncation balance for a second derivative built from analytic gradients.

Reproduce from the repository root, one thread:

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 python3 bench/instanton_gp/run6_case.py
```
