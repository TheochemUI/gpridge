# Run 4

Branch `instanton-gp-coupling`. No push. `git config --show-origin --get-all core.hooksPath` prints nothing.

The posterior-Hessian Newton of run 3 collapses the instanton onto the saddle. Both are stationary, so a small residual is not evidence of the tunneling path. The search below minimises the true action with the true gradient (L-BFGS-B). Curvature during that search is the BFGS update of those gradients. One true-Hessian Newton step polishes the last K if the gradient residual is still above the uncoupled tolerance. The Hill matrix on malonaldehyde uses the true Hessian at the 129 unique beads of the 256-point grid. Threads are pinned to 1. Three runs. κ and the call counts match across the three runs. Wall intervals are 100000 bootstrap medians, seed 0, percentiles 2.5 and 97.5.

True gradients are every Cartesian gradient, including finite-difference shifts.

| | true gradients | true Hessians | κ | rel. error | Hill raw error | wall median (s) | 95% interval (s) |
|---|---:|---:|---:|---:|---:|---:|---|
| malonaldehyde K=14, spectral | 19554 | 352 | 702.211630426039 | | | 36.430927944998984 | [36.28793756900086, 36.744502603] |
| malonaldehyde K=14, coupled | 16223 | 158 | 702.2116161298486 | 2.0358806125648750e-08 | -2.0083462004549801e-08 | 36.507971691999046 | [36.48866622600144, 36.859273436000876] |
| malonaldehyde K=64, spectral | 41088 | 740 | 702.2464401577048 | | | 72.04335765399992 | [71.83472417900157, 72.16506059999847] |
| malonaldehyde K=64, coupled | 37807 | 258 | 702.2464397202151 | 6.2298598312876447e-10 | -6.0896354625583626e-10 | 72.56334237600095 | [72.40072251700076, 73.4021564529994] |
| 27-atom cluster, spectral | 383 | 1 | | | | 8.237863495000056 | [8.22273535900058, 8.278199800999573] |
| 27-atom cluster, coupled | 546 | 2 | | | | 13.679402664000008 | [13.644018057999347, 13.84132339200005] |

## Orbit

A pure GP Newton, line search included, drives the path onto the saddle. At K=8 the initial orbit has b = 4.848032001697832. After the surrogate Newton, b = 1.864154843987791e-18 and the true residual is 1.1383184412439269e-05. The saddle itself has true residual 5.9918366359697724e-05 and b = 0. A line-search rejection was the signal that the surrogate step was not the true descent; retraining on the same collapsed beads does not restore the instanton, because the posterior Hessian still points that way.

The true-action iteration stays delocalised. K=14 coupled, three identical runs:

| K | L-BFGS iterations | true gradients in the search | residual before the polish | b |
|---:|---:|---:|---:|---:|
| 8 | 79 | 2329 | 4.564276913880411e-06 | 8.528606433126411 |
| 14 | 71 | 5046 | 4.733241752614937e-06 | 8.548052060323798 |

That is 29.5 gradients per K=8 iteration and 71.1 per K=14 iteration. The K=14 polish is one Jacobian, 29 Hessians, and takes the residual to the value whose κ is in the table. K=64 adds K=32 (28 iterations, 6825 gradients, residual 3.3235675881587602e-06) and K=64 (7 iterations, 9159 gradients, residual 1.2287730539209217e-05), then one polish of 129 Hessians. Action differences against the uncoupled orbits are 4.9968917892329046e-12 at K=14 and -9.272582701669307e-13 at K=64.

## Hessians

On the converged K=14 orbit the transported saddle Hessian differs from the true Hessian by a median relative Frobenius norm 0.22633263594014663 (maximum 0.25882224503209544). The profiled length scale of the gradient GP fit at those beads is about 11. A squared-exponential kernel in the mass-weighted Cartesian coordinate, with that length, has second derivatives of order 1/ℓ². Gradients on the one-dimensional orbit do not see the transverse Hessian. The joint matrix is the energy-force kernel with jitter 1e-10; it interpolates the gradients and its posterior variance does not track this Frobenius error. There is no inverse-distance kernel in this reduction. The same long-kernel posterior is what made the undamped Newton step singular and the orbit collapse.

Exact Hessian-vector products along the lowest k eigenvectors of the saddle Hessian, used as a rank-k correction of that Hessian, do not repair the Hill raw. The products are vᵀ H_true v, which is what a centred difference of the true gradient along v would return. Cost is two gradients per mode per unique bead (129 beads).

| model | displaced gradients | Hill raw error |
|---|---:|---:|
| saddle Hessian, no correction | 0 | 5.87132968820336 |
| 3 saddle modes | 774 | -4.852320082529019 |
| 7 saddle modes | 1806 | -4.86760633580036 |
| 14 saddle modes | 3612 | -4.171306357038361 |

Replacing the full true Hessian at the beads with the largest relative error, and leaving the saddle Hessian elsewhere:

| beads replaced | Hill raw error |
|---:|---:|
| 1 | 5.774327703791101 |
| 4 | 5.502524678398174 |
| 8 | 5.299748719438014 |
| 16 | 4.931855708225129 |
| 32 | 2.8361959976754747 |
| 64 | 0.7144652607523767 |
| 129 | 1.8189894035458565e-12 |

The raw term reaches 1e-6 only when every unique bead carries its own true Hessian. That is the Hill evaluation in the headline (129 Hessians). The search no longer spends a Hessian on every Newton step, which is why K=14 falls from 352 Hessians to 158 and K=64 from 740 to 258.

## 27-atom cluster

ASE positions are Angstrom and tblite expects Bohr. Passing the Angstrom numbers straight through produced the residual near 200 and the overflowing log κ. In Bohr the same geometry has a mass-weighted force of 6.614791e-04. The finite-difference Jacobian there has condition number 1.4888609602725166e14, so an undamped Newton step is 13.944930433203197 Bohr long and points along the numerical null space. Capping that step does not repair the direction.

L-BFGS-B on the true mass-weighted gradient, 200 iterations, reaches mass-weighted force 2.3513895462140924e-05. The K=1 Galerkin residual, which carries a factor of β, is 0.07425092396342206. The lowest mass-weighted Hessian eigenvalues are -2.6777299289778957e-07 and smaller. None is below -1e-4, so the count of imaginary modes is 0. The H–C distance is 1.0958811792215006 Å: the stationary point is the collapsed product, not a delocalised instanton. The instanton prefactor needs a nonzero orbit length, so κ is not reported. The Hill raw of the constant true Hessian is -577.6846032122296 and the action against that energy is 0.

A GP with a zero prior Hessian, trained on the single gradient at that geometry, has posterior Hessian 0. Its relative Frobenius error against the true Hessian is 1, and the Hill raw of that posterior is not finite. The true-Hessian raw above is the uncoupled value.

## Hardware

Intel Xeon, 8 logical CPUs. MemTotal 49342768 kB. Linux 6.12.94+. Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, tblite 0.8.0.

The cokriging comparison, with Hessian observations added to training, is in `COKRIGING.md`.

## Reproduction

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=python:python/gpr_optim/instanton/spectral
python3 bench/instanton_gp/malo_case.py bare 8,14
python3 bench/instanton_gp/malo_case.py gp 8,14
python3 bench/instanton_gp/malo_case.py bare 8,14,32,64
python3 bench/instanton_gp/malo_case.py gp 8,14,32,64
INSTANTON_HESS_OPTIONS=1 python3 bench/instanton_gp/malo_case.py gp 8,14
python3 bench/instanton_gp/cluster_case.py bare
python3 bench/instanton_gp/cluster_case.py gp
```
