# Run 8

Malonaldehyde, GFN2-xTB, 100 K, one core. Search times below do not include Hill grids. Grid times are listed on their own rows, for both the direct samples and the check at twice the Nyquist count.

## Corrections to the run 7 write-up

These replace statements that the run 7 logs do not support.

The two K=224 rates on the 450-point grid differ by 8.7×10⁻⁹, not 8.7×10⁻¹². (1082.2532459348633 − 1082.2532365201898) / 1082.2532459348633 = 8.7×10⁻⁹.

On the 256-point ladder the successive changes in κ are +5.14×10⁻², −2.55×10⁻³ and −3.31×10⁻³. The last two have the same sign. Their ratio is 1.30, which is not in [0, 1), so there is no geometric tail to add.

Only 1039.3 is stable across K=28, 56 and 112 at 256 points. This is not a converged rate. Quoting 1082.25 next to those values would mix a quadrature change into the mode ladder. Neither number is a converged rate.

The committed cause line records max_sigma_mw = 0.0. No committed log contains 4.89×10⁻³.

In gp.txt, all 35 Newton steps have alpha_trust = 1 and sigma_now above sigma_cap. The variance trust region did not engage. Acceptance was the true-residual halving.

The run 7 direct wall of 270.5 s includes Hill grids. The GP wall of 2047 s does not. They are not a paired timing.

The n=400 timing in that handoff has the dense eigensolve faster than the replacement (5.43×10⁻³ s against 0.35 s). The cost of a dense eigensolve at N ≈ 1.2×10⁴ was not measured.

## Grid

The Hill section keeps indices |n| ≤ nq/4, and those indices couple through the DFT of the Hessian out to nq/2. For a path of degree below K the grid is nq = 4K and the section has K modes. The same formula at every K. k_B is the CODATA 2018 value 3.166811563×10⁻⁶ Eh/K. The Hessian step is 0.02142 Bohr, from the tblite gradient check of 10⁻⁶ Eh/Bohr and the saddle Hessian (see CONSTANTS).

| K | nq | κ | relative change |
|---|---|---|---|
| 14 | 56 | 720.1438857144874 | |
| 28 | 112 | 778.7342161239711 | 7.52×10⁻² |
| 56 | 224 | 788.7886767810411 | 1.27×10⁻² |
| 112 | 448 | 789.2917779132382 | 6.37×10⁻⁴ |

The fluctuation determinant drops the seven eigenvalues of smallest magnitude: three translations, three rotations, and the imaginary-time translation. The unstable curvature stays in the instanton product. The transition-state product omits it after the six rigid modes.

The action is −8.928746 at every row. Doubling the grid at K=112, still with 112 modes, gives κ = 789.306457785033, a relative change of 1.86×10⁻⁵. The last two mode steps shrink by about a factor 20, so a geometric remainder past K=112 is about 0.026 in κ, a relative 3×10⁻⁵. Neither figure is below 10⁻⁶. The integer that K=56, K=112 and the doubled grid share is **789**.

## Gram

On the K=14 beads the force gate is η / ‖w‖₁ = 3.17×10⁻¹⁰. The local window averages 18.875 of the 19 beads, so it is the full set. An inducing cover has 2 points and a force error 1.90×10⁻³, outside the gate. A Kronecker split K_ij,ab ≈ s_ij B_ab has relative Frobenius residual 0.858. The ladder keeps the exact factor and reuses it when the geometries do not change. A resolve of that factor took 3.87×10⁻⁴ s against 0.0158 s to build it, on 19 points.

## Search, same machine

| K | direct s | direct gradients | direct Hessians | GP s | GP gradients | GP Hessians |
|---|---|---|---|---|---|---|
| 2 | 2.30 | 1400 | 25 | 2.32 | 115 | 0 |
| 4 | 5.82 | 4928 | 88 | 10.2 | 3871 | 7 |
| 8 | 11.1 | 11626 | 207 | 7.70 | 4534 | 7 |
| 14 | 8.07 | 16498 | 294 | 34.0 | 8594 | 7 |
| 28 | 10.7 | 22882 | 408 | 39.9 | 12299 | 7 |
| 56 | 20.9 | 35538 | 634 | 16.8 | 13203 | 7 |
| 112 | 41.8 | 60738 | 1084 | 22.8 | 14328 | 7 |
| total | 101.5 | 60738 | 1084 | 133.6 | 14328 | 7 |

In this run every logged Newton step has alpha_trust = 1 and sigma_now above the gate (96 steps). The variance trust region did not engage. Steps were kept or halved from the true residual alone.

The GP search is 14328 gradient evaluations and 7 Hessians, against 60738 and 1084. The wall times are 133.6 s and 101.5 s. One kernel build still dominates the rungs that add geometries. The correlation length covers the bead set, so a window or an inducing set does not shrink that build while staying inside the gate.

## Reproduction

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 python3 bench/instanton_gp/run8_case.py
```

Intel Xeon, 49342768 kB MemTotal, Linux 6.12.94+, CPython 3.12.3, NumPy 2.5.4. One thread.
