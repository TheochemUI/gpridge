# Active learning for the spectral instanton

The spectral instanton of `bench/instanton_gp` writes the orbit as x(τ) = Σₖ cₖ cos(2πkτ/β) over k < K and solves the projected Galerkin equations on the 2K + 1 Clenshaw-Curtis nodes of the half period.
Two searches solve the same equations by Newton's method on the true residual.
The direct search builds its Jacobian from finite-difference Hessians.
The surrogate search builds it from node Hessians that start from a Gaussian-process posterior and learn from the true gradients of its own steps.
`run10_case.py` runs both on malonaldehyde with GFN2-xTB at 100 K and certifies the rate of each.

## Tolerances

Every tolerance follows from the residual tolerance η = 10⁻⁶ Eh/Bohr, the unit roundoff u = 2⁻⁵³ and the machine epsilon ε = 2⁻⁵², or from a measurement on the system (`run10_inputs.py`).

- tblite scales the energy and density thresholds of its self-consistent charge iterations by the accuracy a, and the search sets a = η.
- The gradient noise δ is the ECnoise level of Moré and Wild (Estimating computational noise, 2011) at a = η, sampled at the saddle and at five beads of an orbit.
- The Hessian step h* = (11.25 δ / G₅)^(1/5) minimises the bound h⁴G₅/30 + 1.5δ/h on the five-point stencil error, with G₅ the largest fifth derivative of a gradient component from a halving ladder of five-point Hessians.
- The noise floor ρ = βδ/√(min m) is the largest change that a gradient error of δ can make in the mass-weighted residual, since the quadrature weights sum to β.

## Newton

A trial step is halved while α · max|r| > ρ, the change in the residual that the step predicts, and accepted once the true residual falls by more than a relative √ε.
A rung is converged at a residual of ρ, or at its noise floor, where a step on true Hessians at every node is not accepted.
Rung K pads its orbit with zeros to degree 2K.
The degree is doubled from K = 2 until a padded orbit passes on the nodes of rung 2K.
It passes when its residual there is at most the larger of ρ and the residual of rung K.
The modes K to 2K − 1 are then under the noise.
The padded orbit starts rung 2K, and its even nodes are the nodes of rung K, whose gradients it reuses.

The direct search takes five-point Hessians at h* at every node.
It keeps their Jacobian while its steps are accepted and rebuilds it at the current nodes after a failed step.
The surrogate search starts each node Hessian from the saddle Hessian plus the posterior-mean Hessian of the surrogate.
After an accepted step, Powell's symmetric Broyden formula corrects each node Hessian to the node's secant.
A node is not updated when its Hessian already matches the secant to within 2δ, the most that two gradient errors can make.
A failed step adds a five-point Hessian-vector product along the displacement of each node, four gradients a node, and a second failure adds the full five-point Hessian.
Once every node has its five-point Hessian the Jacobian is the direct one, and a step that still fails is the noise floor.
Every trial of either search is a true evaluation at every node, so the surrogate decides only the curvature.
The GP-NEB methods of Koistinen, Dagbjartsdóttir, Ásgeirsson, Vehtari and Jónsson (J. Chem. Phys. 147, 152720 (2017)) instead relax the path on the surrogate forces and then evaluate the true surface at one image or at all of them.

## Surrogate

The surrogate is a mirror-averaged squared exponential on inverse-distance features, trained on the true energies and gradients less the quadratic expansion at the saddle.
The nugget is the smallest diagonal shift whose bound on the condition number is η/u, from the backward error of a Cholesky factor that runs to completion (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., Theorem 10.3).
The length maximises the marginal likelihood, with the signal variance profiled, on the bracket from the median nearest-neighbour feature distance to the largest one.
Brent's bounded minimiser finds it to the width 2√ε(|log ℓ| + 1/3) within which the minimiser of a smooth function is determined, after a test at each end of the bracket.
A geometry within the resolvable step of a training row, the separation below which the nugget cannot tell two rows apart, replaces that row.

## Rate and error budget

The rate is ln κ from five-point Hessians at h* on a grid of nq frames, through a dense Hill section of M modes.
The bar B is the error budget of a bead instanton of the same system, computed before the spectral run (`reference_ladder.py`, `data/malo-bead-reference.json`).
Its rungs double the beads until the Richardson-extrapolated rate reaches its noise floor.
Its budget adds the extrapolation remainder to the probes of the Hessian step, the charge accuracy and one more Newton step at the top rung.
Three ladders bound the discretisation of the spectral rate, each to at most T = B/6.
They refine the Hill section at a fixed grid, the grid at the certified section, and the orbit through the degrees K/8, K/4, K/2 and K.
A ladder whose last three steps share a sign and contract is bounded by its geometric tail, and any other ladder by the larger of its last two steps.
Three probes bound the rest.
The step probe takes the Hessians at half and twice h*, and the accuracy probe sets a to η/10 and η/100 and converges the saddle and the orbit again.
The orbit probe takes one more Newton step with true Hessians, and compares the rate on the direct orbit of the same degree.
The run passes when the sum U of the six terms is at most B and the rate agrees with the bead reference to within U + B.

## Reproduction

From the repository root, on eight logical CPUs:

```
python3 bench/instanton_gp/run10_inputs.py
python3 bench/instanton_gp/reference_ladder.py
python3 bench/instanton_gp/run10_case.py main
python3 bench/instanton_gp/run10_shift.py
python3 bench/instanton_gp/run10_timing.py --repeats 6
```
