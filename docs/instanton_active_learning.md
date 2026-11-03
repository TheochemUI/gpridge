# Active learning for the spectral instanton

The surrogate is a mirror-averaged squared exponential on inverse-distance features, the Sexpat kernel, trained on the residual of the second-order Taylor polynomial at the saddle. Its length is the maximum of the marginal likelihood under a Jeffreys prior. Its nugget is the smallest diagonal shift that puts the Gram's 2-norm condition number on η/u, with η = 10⁻⁶ the rate tolerance and u = 2⁻⁵².

The Newton residual is the true force at the quadrature nodes. The Jacobian is the surrogate Hessian. A trial step is kept only when the true residual falls; the step is halved until that happens or the step is at unit roundoff. The posterior force standard deviation certifies a step only while it stays under η / ‖w‖₂, the image of the Clenshaw–Curtis weights. If the current orbit is already above that gate, a shorter step is not certified either, and the true residual decides. Koistinen, Maras, Vehtari and Jónsson, J. Chem. Phys. 147, 152720 (2017), acquire the single most uncertain image; a second bead is added only when its conditional variance still exceeds the same force gate. A Hessian-vector product, two gradients, is bought along the rejected step, and a full Hessian only after that direction is already known.

The mode count doubles until the true residual is below η. The initial cosine amplitude is the root of the one-mode Euclidean equation along the unstable mode.

The electronic Hessian step is L(6u)^(1/3), with L the median nearest-neighbour distance. That is the rounding-versus-truncation balance for a second derivative built from analytic gradients.

Reproduce from the repository root, one thread:

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 python3 bench/instanton_gp/run7_case.py
```
