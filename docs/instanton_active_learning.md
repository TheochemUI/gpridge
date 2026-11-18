# Active learning for the spectral instanton

The spectral instanton of `bench/instanton_gp` writes the orbit as x(τ) = Σₖ cₖ cos(2πkτ/β) over k < K and solves the projected Galerkin equations on the 2K + 1 Clenshaw-Curtis nodes of the half period.
Two searches solve the same equations by Newton's method on the true residual.
The direct search builds its Jacobian from finite-difference Hessians.
The surrogate search builds it from node Hessians that start from a Gaussian-process posterior and learn from the true gradients of its own steps.
`run10_case.py` runs both on malonaldehyde with GFN2-xTB at 100 K and certifies the rate of each.

Status: research code. The scripts live in `bench/instanton_gp` and the Python modules in `python/gpr_optim/instanton`. Neither `gprn` nor `gprd` calls them.

## Tolerances

Every tolerance follows from η, u and ε or from a measurement on the system (`run10_inputs.py`).
η = 10⁻⁶ Eh/Bohr is the residual tolerance.
u = 2⁻⁵³ is the unit roundoff and ε = 2⁻⁵² the machine epsilon.

- tblite scales the energy and density thresholds of its self-consistent charge iterations by the accuracy a.
  The search sets a = η.
- The gradient noise δ is the ECnoise level of Moré and Wild at a = η.
  Their paper, Estimating computational noise, appeared in 2011.
  δ is sampled at the saddle and at five beads of an orbit.
- The Hessian step h* = (11.25 δ / G₅)^(1/5) minimises the bound h⁴G₅/30 + 1.5δ/h on the five-point stencil error.
  G₅ is the largest fifth derivative of a gradient component from a halving ladder of five-point Hessians.
- The noise floor ρ = βδ/√(min m) is the largest change that a gradient error of δ can make in the mass-weighted residual.
  The bound follows from the quadrature weights, which sum to β.

## Newton

A trial step is halved while α · max|r| > ρ.
α · max|r| is the change in the residual that the step predicts.
The step is accepted once the true residual falls by more than a relative √ε.
A rung is converged at a residual of ρ or at its noise floor.
At the noise floor a step on true Hessians at every node is not accepted.
Rung K pads its orbit with zeros to degree 2K.
The degree is doubled from K = 2 until a padded orbit passes on the nodes of rung 2K.
It passes when its residual there is at most the larger of ρ and the residual of rung K.
The modes K to 2K − 1 are then under the noise.
The padded orbit starts rung 2K, and its even nodes are the nodes of rung K, whose gradients it reuses.

The direct search takes five-point Hessians at h* at every node.
It keeps their Jacobian while its steps are accepted and rebuilds it at the current nodes after a failed step.
The surrogate search starts each node Hessian from the saddle Hessian plus the posterior-mean Hessian of the surrogate.
After an accepted step, Powell's symmetric Broyden formula corrects each node Hessian to the node's secant.
A node is not updated when its Hessian already matches the secant to within 2δ.
2δ is the most that two gradient errors can make.
A failed step adds a five-point Hessian-vector product along the displacement of each node.
Each product costs four gradients.
A second failure adds the full five-point Hessian.
Once every node has its five-point Hessian the Jacobian is the direct one.
A step that still fails then marks the noise floor.
Every trial of either search is a true evaluation at every node, so the surrogate decides only the curvature.
The GP-NEB methods relax the path on the surrogate forces instead.
They then evaluate the true surface at one image or at all of them.
Koistinen, Dagbjartsdóttir, Ásgeirsson, Vehtari and Jónsson introduced that scheme in J. Chem. Phys. 147, 152720 (2017).

## Python package

No release of `gpr_optim` is on a package index yet, so install from a checkout.
From the repository root, `pip install '.[instanton]'` builds the package and adds the optional numerical dependency (SciPy 1.10 or later).
The installed package exposes `gpr_optim.instanton.solve.TruePotential`,
`gpr_optim.instanton.gate.Gate`, the bead solvers under `gpr_optim.instanton.bead`,
and the spectral solvers under `gpr_optim.instanton.spectral`.
For example:

```python :requires gpr_optim
from gpr_optim.instanton.manifold_ef import ManifoldEnergyForce
from gpr_optim.instanton.solve import TruePotential
from gpr_optim.instanton.spectral.cc_galerkin import newton_cc
```

The `test` extra supplies the dependencies for the package tests.
Against a wheel built from the checkout, the import and analytic-Hessian checks run with:

```bash :eval no :why runs the package test suite, which the pytest target already runs
python -m pytest python/tests/test_wheel.py python/tests/test_instanton_gp.py -v
```

## Surrogate

The surrogate is a mirror-averaged squared exponential on inverse-distance features.
It is trained on the true energies and gradients less the quadratic expansion at the saddle.
The nugget is the smallest diagonal shift whose bound on the condition number is η/u.
The bound comes from the backward error of a Cholesky factor that runs to completion.
Higham gives it in Accuracy and Stability of Numerical Algorithms, 2nd ed., Theorem 10.3.
The length maximises the marginal likelihood with the signal variance profiled.
Its bracket runs from the median nearest-neighbour feature distance to the largest one.
Brent's bounded minimiser finds it after a test at each end of the bracket.
It stops at the width 2√ε(|log ℓ| + 1/3).
Rounding cannot fix the minimiser of a smooth function more finely than that.
A geometry within the resolvable step of a training row replaces that row.
The resolvable step is the separation below which the nugget cannot tell two rows apart.

## Rate and error budget

The rate is ln κ from five-point Hessians at h* on a grid of nq frames, through a dense Hill section of M modes.
The bar B is the error budget of a bead instanton of the same system.
`reference_ladder.py` computes it before the spectral run and writes `data/malo-bead-reference.json`.
Its rungs double the beads until the Richardson-extrapolated rate reaches its noise floor.
Its budget adds the extrapolation remainder to three probes.
They probe the Hessian step, the charge accuracy and one more Newton step at the top rung.
Three ladders bound the discretisation of the spectral rate, each to at most T = B/6.
The section ladder refines the Hill section at a fixed grid.
The grid ladder refines the grid at the certified section.
The path ladder runs the orbit through the degrees K/8, K/4, K/2 and K.
A ladder whose last three steps share a sign and contract is bounded by its geometric tail.
Any other ladder is bounded by the larger of its last two steps.
Three probes bound the rest.
The step probe takes the Hessians at half and twice h*.
The accuracy probe sets a to η/10 and η/100 and converges the saddle and the orbit again.
The orbit probe takes one more Newton step with true Hessians.
It also compares the rate on the direct orbit of the same degree.
The run passes when the sum U of the six terms is at most B and the rate agrees with the bead reference to within U + B.

## Reproduction

From the repository root, on eight logical CPUs:

```bash :eval no :why reproduces the run-10 timing study on eight logical CPUs, using the benchmark workflow
python3 bench/instanton_gp/run10_inputs.py
python3 bench/instanton_gp/reference_ladder.py
python3 bench/instanton_gp/run10_case.py main
python3 bench/instanton_gp/run10_shift.py
python3 bench/instanton_gp/run10_timing.py --repeats 6
```
