# Run 6

Malonaldehyde, GFN2-xTB, 100 K. The surrogate is the mirror-averaged Sexpat inverse-distance kernel. The true Galerkin residual, not the surrogate residual, is the stopping test. It falls below 10⁻⁶.

## Result

| | direct | GP, then true-surface polish |
|---|---|---|
| K | 14 | 14 |
| true residual | 2.165864276381624×10⁻⁹ | 8.978077225358984×10⁻⁷ |
| b | 8.548047144284418 | 8.548047742793639 |
| action | −8.928725982229778 | −8.92872598209649 |
| κ | 1039.2491264228167 | same orbit |

The actions differ by 1.33×10⁻¹³ and the orbit lengths by 5.99×10⁻⁷. The Hill prefactor was evaluated on the direct coefficients of that orbit. The GP coefficients were not written out before the next mode doubling, so a second Hill grid was not run. On this path the two are the same orbit.

Continuing the direct path from K=14 to K=28 changes the action by 4.69×10⁻⁸ and κ from 1039.2491264228167 to 1039.3004842715495, a relative change of 4.94×10⁻⁵. The Galerkin residual is below 10⁻⁶ at K=14. The prefactor is not yet stable to 10⁻⁶ under one further doubling. That is the same size of shift seen previously between K=14 and K=64.

## Calls

Gradient evaluations count a centre gradient and every finite-difference shift.

| | gradient evaluations | Hessians |
|---|---|---|
| direct search, through K=14 | 12824 | 229 |
| direct search, through K=28 | 19208 | 343 |
| GP search, through the converged K=14 residual | 18202 | 317 |
| Hill grid for κ (129 beads) | 7095 | 129 |

The GP number is the counter after the last surrogate outer at K=14 (11735) plus that stage's true-surface polish (6467). It is larger than the direct search through the same K. The surrogate Newton on its own stalls with a true residual near 0.03. The step that reaches 8.98×10⁻⁷ is a Newton iteration on the true surface, started from the surrogate orbit, and those Hessians are the bulk of the 317. Active learning finds the orbit. It does not yet spend fewer true Hessians than the direct solve.

## Seed and kernel

The electronic Hessian step is L(6u)^(1/3) = 2.2717507776645966×10⁻⁵ Bohr, with L = 2.064572762303456 Bohr the median nearest-neighbour distance. The initial cosine amplitude is the root of the one-mode instanton equation, 0.44439023451011817 Bohr. The crossover temperature read from the unstable curvature is 286.67 K, so 100 K is below crossover. The mirror is the involution [4, 3, 2, 1, 0, 5, 8, 7, 6], aligned RMSD 1.016×10⁻⁴ Bohr.

Acquisition follows Koistinen, Dagbjartsdóttir, Ásgeirsson, Vehtari and Jónsson, J. Chem. Phys. 147, 152720 (2017): the bead of largest posterior force uncertainty or true-minus-surrogate force residual, and a second bead only when its conditional variance still exceeds 10⁻⁶. Inside one feature length the Newton curvature is the measured Hessian. The nugget is the shift that puts the Gram on the condition ceiling η/u.

## Wall time and hardware

Direct ladder through K=28, including its Hill grid: 47.85 s. GP ladder through the converged K=14 residual: 1 h 28 min. One core.

Intel Xeon. 49342768 kB reported by MemTotal. Linux 6.12.94+, CPython 3.12.3, NumPy 2.5.4. `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `NUMEXPR_NUM_THREADS` were 1.

## Reproduction

From the repository root:

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 python3 bench/instanton_gp/run6_case.py
```

The constants and their derivations are in `CONSTANTS.md`.
