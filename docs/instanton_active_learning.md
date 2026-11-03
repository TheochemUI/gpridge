# Active learning for the spectral instanton

The surrogate is a mirror-averaged squared exponential on inverse-distance features, the Sexpat kernel, trained on the residual of the second-order Taylor polynomial at the saddle. Its length is the maximum of the marginal likelihood under a Jeffreys prior. Its nugget is a sufficient diagonal shift for a stated condition-number target. The target uses the unit roundoff u = 2⁻⁵³. Machine epsilon is 2⁻⁵² and is not that roundoff.

The Newton residual is the true force at the quadrature nodes. The Jacobian is the surrogate Hessian. A trial step is kept only when the true residual falls. The step is halved until that happens or the step is below machine epsilon times the coefficient scale. On the run that produced the logged Newton steps, the posterior force std was above the gate at every step, so the variance trust region returned a scale of 1 and did not accept or reject anything. Acceptance was the true-residual halving. Koistinen, Maras, Vehtari and Jónsson, J. Chem. Phys. 147, 152720 (2017), acquire the single most uncertain image. A second bead is added only when its conditional variance still exceeds the force gate. The gate is η divided by the 1-norm of the Clenshaw–Curtis weights, which does not assume independent bead errors.

The initial cosine amplitude is the root of the one-mode Euclidean equation along the unstable mode. The Hill grid is four times the path degree at every mode count.

Reproduce from the repository root, one thread:

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 python3 bench/instanton_gp/run8_case.py
```
