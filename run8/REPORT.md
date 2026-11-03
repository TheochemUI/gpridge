# Run 8

Malonaldehyde, GFN2-xTB, 100 K, one core. The search is the Run 7 true-force Newton. The Hill grid is now the same Nyquist rule at every K, and the Gram is not rebuilt when the geometries are unchanged.

## The rate

`hill_log_ratio` keeps Fourier indices |n| ≤ nq/4. Couplings among them use the DFT of the Hessian out to nq/2, which is the Nyquist frequency of the grid. A path of degree below K therefore takes nq = 4K and a Hill section of K modes. The old 256-point grid was four times a section fixed at 64 modes. It is not the Nyquist grid of a K=112 path, and it is not the same rule as the 450-point grid. That is the 4% jump.

With nq = 4K at every K:

| K | nq | modes | κ | relative change |
|---|---|---|---|---|
| 14 | 56 | 14 | 721.7787655976957 | |
| 28 | 112 | 28 | 933.9191496918896 | 0.227 |
| 56 | 224 | 56 | 1033.584374278231 | 0.0964 |
| 112 | 448 | 112 | 1057.595961051308 | 0.0227 |

The action is −8.928726 at every row. The prefactor is what moves. The last three values have successive differences in the ratio 0.24, so a geometric tail beyond K=112 is about 7.6 in κ, a relative 7×10⁻³. Doubling the grid at fixed section (K=112, nq=896) gives κ = 1069.80476618787, a relative 1.14×10⁻² from the Nyquist grid. Neither change is below 10⁻⁶, and the ratio is still falling, so a Richardson correction would invent digits the samples do not support.

The rate, to the digits that agree between the K=112 Nyquist value and its doubled grid, is **1.07×10³**. The 10⁻⁶ target is not met. The limiting piece is the Fourier content of the Hessian along the orbit, not the path geometry: the orbit length has already settled at 8.54803.

## The four Gram methods

Measured on the 29 beads of the K=14 orbit. The force gate there is 1.69×10⁻⁹.

| method | cost on this set | force error | inside the gate |
|---|---|---|---|
| full factor | 0.088 s | 0, exact | yes |
| incremental resolve | 8.3×10⁻⁴ s | 0, exact | yes |
| local window | 0.75 s, mean window 29 of 29 | 2.0×10⁻¹³ | yes, and not smaller |
| inducing cover | m = 1, fit 1.9×10⁻³ s | 9.95×10⁻⁵ | no |
| Kronecker sᵢⱼ Bₐᵦ | | relative Frobenius 0.867 | no |

One feature length covers every bead of this orbit, so a local window is the full Gram and an inducing cover is a single geometry. The cover cannot carry the force variation along the path. The joint Gram does not factor along the bead index. The eligible methods are the exact ones. The resolve step is about 100 times faster than a refactor on this set, so the ladder uses it.

## Wall time and gradients

Search only, same machine. Cumulative.

| K | direct seconds | direct gradients | direct Hessians | GP seconds | GP gradients | GP Hessians |
|---|---|---|---|---|---|---|
| 2 | 1.89 | 1120 | 20 | 8.18 | 85 | 0 |
| 4 | 4.96 | 4144 | 74 | 46.5 | 265 | 0 |
| 8 | 6.26 | 7952 | 142 | 210 | 571 | 0 |
| 14 | 7.99 | 12824 | 229 | 114 | 745 | 0 |
| 28 | 10.4 | 19208 | 343 | 174 | 973 | 0 |
| 56 | 20.7 | 31864 | 569 | 70.5 | 1199 | 0 |
| 112 | 41.8 | 57064 | 1019 | 422 | 1649 | 0 |
| total | 94.8 | 57064 | 1019 | 1046 | 1649 | 0 |

The gradient count is lower at every rung, and no Hessian is purchased. The wall time is not. K=56 adds no geometries, so the factor is reused (0.27 s of fit, 70.5 s for the rung, against 20.7 s direct). K=8 and K=112 each build the joint derivative kernel once, and that build is longer than the direct rung: the kernel is a dense n×n×27×27 tensor, and the correlation length is too long for a window or an inducing set to shrink it without leaving the force gate.

Against the Run 7 total of 2047 s through K=224, the reused factor is what removed the repeated eigensolves. It does not make the remaining kernel assembly as cheap as a GFN2 Hessian.

## Reproduction

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 python3 bench/instanton_gp/run8_case.py
```

Intel Xeon, 49342768 kB MemTotal, Linux 6.12.94+, CPython 3.12.3, NumPy 2.5.4. One thread.
