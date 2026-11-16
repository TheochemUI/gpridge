# Fixed-ceiling principled nugget

The border Cholesky update is exact only when the leading principal submatrix does not change. The Marchildon–Zingg shift \(\eta = N/(\kappa-1)\) changes every diagonal when \(N\) grows, so the existing append refuses it.

The replacement sizes \(\eta\) for the active-set ceiling instead of the live row count. \(\kappa = 1/\sqrt{\varepsilon}\). The ceiling is the configured `--gp-adaptive-prune-max` times the joint channel count \(1+3n_{\mathrm{moving}}\). While the live order stays at or below that ceiling, \(\eta\) is constant, the leading block is the one already factored, and

\[
\mathrm{cond}(K_{\tilde{}}+ \eta I) \le \frac{N+\eta}{\eta} \le \kappa.
\]

Past the ceiling, \(\eta\) follows the live order again and the append rebuilds. With no ceiling configured, the coefficient stays proportional to \(N\) and the append does not run.

`CeilingNuggetAppendMatchesFreshFactorization` checks that a one-geometry append under this \(\eta\) matches a fresh factorization. `CountDependentNuggetDoesNotAppend` checks that the old count-dependent coefficient still rebuilds. `PrincipledNugget.CeilingShiftBoundsEverySmallerOrder` checks the bound on a near-singular kernel.

## Conditioning on the 44 cells

\(\eta\) used the canonical ceiling, 128 geometries. Every prefix of the 21-image path of every cell was diagonalized (924 Grams). None exceeded \(\kappa\). The largest ratio was 0.0297, `baker/02_hcch` at 21 images.

At the ceiling itself, the two stiffest small cells and oxirane:

| cell | images | condition | condition / \(\kappa\) |
|---|---:|---:|---:|
| 02_hcch | 128 | \(1.24\times 10^{7}\) | 0.185 |
| 01_hcn | 128 | \(1.07\times 10^{7}\) | 0.160 |
| 16_oxirane | 96 | \(5.06\times 10^{5}\) | 0.0075 |

\(\kappa \approx 6.71\times 10^{7}\).

## Search gate

Not run. The perturbed-repeat runner is not on `develop`, and this environment has no pixi scalapack toolchain, no Zenodo extract, and no UMA packages, so the 44-cell seeded repeats could not be executed. Calls, wall, and saddle identity are therefore unmeasured. The change alters \(\eta\) on every fit below the ceiling, which is a behavior change, so it is not fast-forwarded.

## CSV

`bench/gp/nugget_ceiling_cond.csv` sha256 `d103fb84836670ce53787b6cdc4711546e99093bfa9aeb6b9e49e4c390624ae3`
