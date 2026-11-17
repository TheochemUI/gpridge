# Run 7

Malonaldehyde, GFN2-xTB, 100 K, one core. The surrogate is the mirror-averaged Sexpat kernel. The Newton residual is the true force. The Jacobian is the surrogate Hessian. The step is accepted only when the true residual falls.

## Why the surrogate stalled

An unconstrained surrogate Newton on the K=2 seed stops at a surrogate residual of 5.001×10⁻¹⁰ with a true residual of 0.1326. The posterior mass-weighted force std at that orbit is 4.89×10⁻³, above the force gate 6.77×10⁻¹⁰, so the variance does not certify the point the mean calls stationary. The Cartesian correlation length is 0.669 Bohr and the bead spacing is 0.272 Bohr, a ratio of 2.46. The predicted Hessian at the worst bead has relative Frobenius error 0.125, and the directional error along the step is 0.0431. The mean is stationary for the surrogate and not for the true force, because the right-hand side was the surrogate force and the curvature is smoother than the orbit.

Putting the true force on the right-hand side, and halving the step until that true residual falls, removes the stall. No Hessian-vector product and no full Hessian was purchased on the converged ladder.

## True evaluations

Search only. A gradient evaluation is a centre gradient or a finite-difference shift. The Hill grid that produces κ is listed separately.

| ladder | direct gradients | direct Hessians | GP gradients | GP Hessians | direct wall | GP wall |
|---|---|---|---|---|---|---|
| through K=14 | 12824 | 229 | 755 | 0 | 21.1 s search | 207 s |
| through K=112 | 57064 | 1019 | 1659 | 0 | 95.4 s search | 1021 s |
| through K=224 | 107352 | 1917 | 2557 | 0 | 270.5 s including Hill grids | 2047 s |

The GP search uses fewer true evaluations at every rung. Through K=224 the ratio is 2557 / 107352. The wall time is longer. It is the joint Gram: N = n(1+d) with d = 27, factored at every length trial. The K=224 stage, n = 557, took 1025 s of that 2047 s.

One Hill grid on the K=224 GP orbit, 226 unique frames, added 226 Hessians and 12204 displaced gradients. The direct K=224 grid is the same size. With that grid included, the GP route is still 14987 gradient evaluations against 107352 plus the direct grid.

## κ

Fixed Hill grid of 256 points, which resolves modes through 128:

| K | κ | relative change from the previous K |
|---|---|---|
| 14 | 1039.2491264228167 | |
| 28 | 1039.3004842715495 | 4.94×10⁻⁵ |
| 56 | 1039.2979352042416 | 2.45×10⁻⁶ |
| 112 | 1039.2946241224672 | 3.19×10⁻⁶ |

From K=56 to K=112 the values move by 3.2×10⁻⁶ and the differences change sign. A geometric tail needs a ratio in [0, 1). That ratio is not in the interval, so there is no Richardson correction. The rate tolerance η = 10⁻⁶ is the target and is not met by this scatter. The digits that are stable are **1039.30**.

At K=224 the Nyquist grid is 450 points. On that grid the direct path gives κ = 1082.2532459348633 and the GP path gives κ = 1082.2532365201898. The relative difference is 8.7×10⁻¹². The orbit is the same. The 4% move from 1039.30 to 1082.25 is the change of Hill grid, not the change of path: the orbit length only moves from 8.54802894 to 8.54802974. Quoting 1082.25 as a more converged rate would mix a quadrature change into the mode ladder.

## The K=28 factorization

The previous refactorization called a dense eigensolve on the joint Gram. For n geometries the matrix is N = n(1+27) on a side. A 400×400 eigensolve took 5.43×10⁻³ s. At the size that hung, n ≈ 430 and N ≈ 1.2×10⁴, the cubic ratio (N/400)³ puts one eigensolve near 150 s, and the marginal likelihood called it on every trial. That is the hang.

The nugget is now the ceiling shift read from the largest and smallest eigenvalues of one Cholesky factor. K=28 returned in 453 s and K=224 returned in 1025 s. The cost is still cubic in N. It is no longer an eigensolve that does not return.

## Reproduction

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 python3 bench/instanton_gp/run7_case.py
```

Intel Xeon, 49342768 kB MemTotal, Linux 6.12.94+, CPython 3.12.3, NumPy 2.5.4. One thread.
