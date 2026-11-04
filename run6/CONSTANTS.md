# Constants

No value in this run is chosen for malonaldehyde. Each one is fixed by the rate tolerance, by binary64 roundoff, or by a root of the instanton equation.

| quantity | value | where it comes from |
|---|---|---|
| rate tolerance η | 10⁻⁶ | Relative accuracy required of κ. The action must be stable to η because δ log κ = δS, and the true Galerkin residual must fall below η. |
| unit roundoff u | 2⁻⁵² | IEEE-754 binary64. |
| condition ceiling | η / u = 4.503599627370496×10⁹ | A 2-norm condition number κ loses about log₁₀(κ) digits (Trefethen and Bau, *Numerical Linear Algebra*, Lecture 12). binary64 has −log₁₀(u) digits. κ u ≤ η leaves a relative accuracy η in the solved weights. The Sexpat nugget is the smallest diagonal shift that puts the Gram on this ceiling. It is not a separate noise hyperparameter. |
| length prior | flat on log ℓ | Jeffreys prior for a scale, p(ℓ) ∝ 1/ℓ (Jeffreys, Proc. R. Soc. A, 1946). The posterior mode is the maximum of the log marginal likelihood (Rasmussen and Williams, *Gaussian Processes for Machine Learning*, Ch. 5). σ² is the profiled maximizer yᵀ K₁⁻¹ y / n. |
| length bracket | median nearest-neighbour feature distance to the maximum separation | Distances the training set actually contains. |
| evidence stop | a refit that raises the log marginal by less than 1 | Kass and Raftery, JASA 90, 773 (1995): 2 log B < 2 is not worth more than a bare mention. |
| optimiser tolerance | √u | Square root of roundoff, where a finite-difference maximizer has exhausted binary64. |
| electronic Hessian step | L (6u)^(1/3) | L is the median nearest-neighbour bond length. The error in a Hessian column built from analytic gradients is h²/6 · ‖∂³g‖ + ε_g / h. With ‖∂³g‖ ~ S/L³ and ε_g ~ u S/L the balance is the cube root, not the square root that would apply to a first derivative of the energy. |
| cosine amplitude | root of the one-mode instanton equation | z = A cos(2π τ / β) along the unstable mode. A is the root of the projected Euclidean equation ∫ (z̈ − ∂V/∂z) cos = 0, found by expanding the trial amplitude by e until the residual changes sign and then bisecting down to the electronic step. The local quartic at the barrier top is recorded and not used: it does not see the wells. |
| mirror | element-preserving involution of least RMSD between +d and −d along that mode | Identical nuclei. No RMSD cutoff. |
| acquisition | max(σ, δ) / η > 1, then √(1−ρ²) | Koistinen, Dagbjartsdóttir, Ásgeirsson, Vehtari and Jónsson, J. Chem. Phys. 147, 152720 (2017), evaluate the true surface at the largest posterior uncertainty. δ is the true-minus-surrogate mass-weighted force residual. A further bead is added only when its variance conditional on the beads already chosen still exceeds η. ρ is the prior correlation of the Sexpat energy kernel. |
| Hessian use | nearest observed true Hessian inside one feature length | The kernel is e⁻¹ at one feature length. Inside that ball the Newton curvature is the measured Hessian. Outside it the curvature is the GP. |
| Newton stop | residual < η, or the line search reaches a step below u times the coefficient scale, or damping λ has been searched from ‖J‖ u to ‖J‖ | No iteration count and no fixed step cap. A trial with orbit length below the kinetic energy of one electronic step is the saddle, not the instanton. |
| mode ladder | 2, 4, 8, 14, 28, … | Doubling the cosine content. Stop when two successive converged actions differ by less than η. 14 is the comparison resolution; the next doubling is the action test, not a cap. |
| temperature | 100 K | The malonaldehyde comparison. |
| Boltzmann constant | 3.1668152×10⁻⁶ Hartree/K | The value already used by the spectral solver, so both legs of the comparison share it. |
| removed Hill modes | 7 | Three translations, three rotations, and the unstable mode. |
| dealiasing | M = 2K | Products of modes below K have degree at most 2(K−1). |

The Hill-instanton GP literature does not fix this loop. The acquisition rule above is the GP-NEB rule of Koistinen et al. (2017) applied to quadrature beads, with the conditional-variance batch test required once more than one bead can exceed the tolerance.
