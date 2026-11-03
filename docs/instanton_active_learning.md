# Active learning for the spectral instanton

The surrogate is a mirror-averaged squared exponential on inverse-distance features, the Sexpat kernel, trained on the residual of the second-order Taylor polynomial at the saddle. Its length is the maximum of the marginal likelihood under a Jeffreys prior. Its nugget is a sufficient diagonal shift for a stated condition-number target. The target uses the unit roundoff u = 2⁻⁵³. Machine epsilon is 2⁻⁵² and is not that roundoff.

The Newton residual is the true force at the quadrature nodes. The Jacobian is the surrogate Hessian. A trial step is kept only when the true residual falls. The step is halved until that happens or the step is below machine epsilon times the coefficient scale. The variance trust region limits the same step by the posterior standard deviation of the Galerkin image, sum_i w_i cos(k θ_i) g_i / sqrt(m). A full step is kept when that standard deviation does not rise above the larger of the residual tolerance and its value on the current orbit. Dividing the tolerance by the 1-norm of the weights is a sufficient per-bead bound. Those weights sum to β, so the bound lies below the posterior on the logged orbits and never chose a scale. Koistinen, Maras, Vehtari and Jónsson, J. Chem. Phys. 147, 152720 (2017), acquire the single most uncertain image. A second bead is added only when its conditional variance still exceeds that per-bead bound.

The initial cosine amplitude is the root of the one-mode Euclidean equation along the unstable mode. The Hill section starts at 14 modes and doubles. The grid is four points per mode. The section stops when the geometric tail of ln κ and a doubling of the grid are both under 10^{-7}, and the path degree is held to the same bar. 10^{-7} is the smallest power of ten above the reference-ladder half-widths 1.402×10^{-8} at 150 K and 7.279×10^{-9} at 300 K.

Reproduce from the repository root, one thread:

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 python3 bench/instanton_gp/run8_case.py
```
