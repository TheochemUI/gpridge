# Constants

No value is chosen for malonaldehyde. Each one is fixed by the rate tolerance, by binary64 roundoff, or by the quadrature that defines the residual.

| quantity | value | where it comes from |
|---|---|---|
| rate tolerance η | 10⁻⁶ | Relative accuracy required of κ. The true Galerkin residual has to fall below η, and a relative change in κ below η is the target for the mode ladder. |
| unit roundoff u | 2⁻⁵² | IEEE-754 binary64. |
| condition ceiling | η / u = 4.503599627370496×10⁹ | A 2-norm condition number κ loses about log₁₀(κ) digits (Trefethen and Bau, *Numerical Linear Algebra*, Lecture 12). κ u ≤ η leaves a relative accuracy η in the solved weights. |
| nugget | smallest diagonal shift with κ₂(K) = η / u | Computed from the largest and smallest eigenvalues of one Cholesky factor (power iteration on the factor and on its inverse), not from a dense eigensolve of the Gram. |
| length prior | flat on log ℓ | Jeffreys prior for a scale. The mode is the maximum of the log marginal likelihood. σ² is profiled. |
| evidence stop | a refit that raises the log marginal by less than 1 | Kass and Raftery, JASA 90, 773 (1995). |
| electronic Hessian step | L (6u)^(1/3) | L is the median nearest-neighbour distance. Central differences of an analytic gradient balance truncation h²/6 against roundoff at the cube root, not the square root that would apply to a first derivative of the energy. |
| force gate | η / ‖w‖₂ | The Galerkin component is Σᵢ wᵢ cos(k θᵢ) gᵢ. Independent bead errors give std(r) ≤ ‖w‖₂ std(g). In mass-weighted units the posterior force std has to be at most η / ‖w‖₂ for that std to stay under the residual tolerance. For an unweighted sum of n equal contributions the same bound is η/√n. Here the weights are the Clenshaw–Curtis weights, so the factor is ‖w‖₂ rather than √n. |
| trust region | the set of orbits whose posterior force std is at most the gate | If the current orbit is already outside that set, a shorter step is not inside it. The true residual then accepts or rejects the step. Backtracking halves the step until the true residual falls or the step is below u times the coefficient scale. |
| cosine amplitude | root of the one-mode instanton equation | Expand by e until the unstable-mode residual changes sign, then bisect down to the electronic step. |
| mirror | element-preserving involution of least RMSD between +d and −d along that mode | Identical nuclei. No cutoff. |
| acquisition | Koistinen, Dagbjartsdóttir, Ásgeirsson, Vehtari and Jónsson, J. Chem. Phys. 147, 152720 (2017) | The bead of largest posterior uncertainty or true-minus-surrogate force error, in units of the force gate. A second bead is added only when its variance conditional on the beads already chosen still exceeds the gate. √(1−ρ²) is the GP update. |
| Hessian-vector product | two gradients | Bought along the Newton displacement when a true-residual line search does not descend. A full Hessian (2d gradients) is bought only once that direction is already known, because searching the remaining directions one at a time costs as much as the stencil. On this run the line search descended without either purchase. |
| mode ladder | 2, 4, 8, 14, 28, 56, 112, 224 | Doubling, with 14 the historical comparison resolution. Stop the direct κ ladder when the relative change is below η or a contracting geometric tail is below η. A ratio of successive differences outside [0, 1) is not extrapolated. |
| Hill grid | max(256, 2K+2) | 256 resolves modes through 128, which covers K=112. 2K+2 is the Nyquist count for mode K. A change of grid is not a change of path. |
| removed Hill modes | 7 | Three translations, three rotations, and the unstable mode. |
| Boltzmann constant | 3.1668152×10⁻⁶ Hartree/K | Shared with the spectral solver so both legs use the same temperature. |
