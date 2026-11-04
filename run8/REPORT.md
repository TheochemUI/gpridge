# Run 8

Malonaldehyde, GFN2-xTB, 100 K, one core. Search times below do not include the Hill grids. Those grids are the rate certificate, on their own rows.

## The rate

The bar on |Δ ln κ| is 10^{-7}, the smallest power of ten above the reference-ladder half-widths 1.402×10^{-8} (150 K) and 7.279×10^{-9} (300 K). A relative change in κ and a change in ln κ agree at this size.

The section and the grid are doubled until that bar is met. Nothing is stopped at a chosen K. On one quadrature the Hill section doubles from 14. The mode tail is the geometric remainder |Δ ln κ| r/(1−r) with r the magnitude ratio of the last two steps. The grid then doubles, and the same remainder is required of those steps. The path degree is compared at the section that already meets the mode tail.

The SCC accuracy is 0.01. At the library default 1.0 the saddle gradient still moves by 5×10^{-6} when the threshold is tightened, and the grid step in ln κ stays near 2×10^{-5}.

| nq | modes | κ | grid step in ln κ | grid tail |
|---|---|---|---|---|
| 224 | 56 | 786.5323390045673 | | |
| 448 | 56 | 786.532148300031 | 2.42×10^{-7} | |
| 896 | 56 | 786.5320336508651 | 1.46×10^{-7} | 2.20×10^{-7} |
| 1792 | 56 | 786.5320968719726 | 8.04×10^{-8} | 9.88×10^{-8} |

On the nq=1792 sample the mode tail at 56 modes is 2.92×10^{-10}. The path degrees 56 and 112 give the same κ at 56 modes and nq=224, so the path step is 0. The sum of the three remainders is 9.91×10^{-8}.

**κ = 7.865321×10^{2}**, relative error **9.91×10^{-8}**.

The certificate used 61767 xTB gradient evaluations. The accepted section is 56 modes on a 1792-point grid.

## Corrections carried from the run 7 logs

The two K=224 rates on the 450-point grid differ by 8.7×10^{-9}. (1082.2532459348633 − 1082.2532365201898) / 1082.2532459348633 = 8.7×10^{-9}.

On the 256-point ladder the successive changes in κ are +5.14×10^{-2}, −2.55×10^{-3} and −3.31×10^{-3}. The last two have the same sign. Their ratio is 1.30, which is not in [0, 1).

Only 1039.3 is stable across K=28, 56 and 112 at 256 points. This is not a converged rate. Quoting 1082.25 next to those values mixes a quadrature change into the mode ladder.

The committed cause line records max_sigma_mw = 0.0. No committed log contains 4.89×10^{-3}.

In the run 7 gp log, all 35 Newton steps have alpha_trust = 1. The direct wall of 270.5 s includes Hill grids. The GP wall of 2047 s does not.

## Why the variance scale stayed at 1

The trust region compares the posterior standard deviation of the Galerkin image, sum_i w_i cos(k θ_i) g_i/√m, with the residual tolerance 10^{-6}. On all 55 Newton steps of this run that image standard deviation was between 2.3 and 89. The per-bead sufficient bound η/‖w‖_1 is 3.17×10^{-10}, because the weights sum to β. Both thresholds sit below the posterior, so the certified set is empty and every shorter step is outside it as well. The scale stays 1. The true residual accepts the step.

The surrogate is still the Newton Jacobian. This search used 5441 gradients and 7 Hessians in 76.3 s. The direct search used 45416 gradients and 811 Hessians in 90.9 s.

## Search, same machine

| K | direct s | direct gradients | direct Hessians | GP s | GP gradients | GP Hessians |
|---|---|---|---|---|---|---|
| 2 | 2.31 | 1120 | 20 | 2.95 | 115 | 0 |
| 4 | 6.01 | 4144 | 74 | 10.6 | 3637 | 7 |
| 8 | 9.53 | 8904 | 159 | 28.6 | 4385 | 7 |
| 14 | 9.68 | 13776 | 246 | 5.16 | 4762 | 7 |
| 28 | 12.6 | 20160 | 360 | 4.31 | 4990 | 7 |
| 56 | 25.1 | 32816 | 586 | 2.81 | 5216 | 7 |
| 112 | 24.8 | 45416 | 811 | 21.8 | 5441 | 7 |
| total | 90.9 | 45416 | 811 | 76.3 | 5441 | 7 |

On the K=14 beads the local window averages 18.875 of 19, the inducing cover has 2 points with force error 1.90×10^{-3}, and the Kronecker residual is 0.858. The ladder keeps the exact factor. A resolve took 4.0×10^{-4} s against 0.017 s to build it.

## Reproduction

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 python3 bench/instanton_gp/run8_case.py
```

Intel Xeon, 49342768 kB MemTotal, Linux 6.12.94+, CPython 3.12.3, NumPy 2.5.4. One thread.
