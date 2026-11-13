# Upstream requests

Things this tree needs from rgpot, rgmin or rgsaddle and does not
reimplement.

## rgpot

- A `PotentialBase` whose pairs take per-atom Lennard-Jones diameters
  (or per-element Morse parameters) and the minimum image of the cell.
  `rgpot_lj_pair` and `rgpot_lj_arithmetic_gradient` are the kernels.
  The arithmetic cluster call has one cutoff and no minimum image, so
  the prior in `gpr/prior/RgpotLjPriorMean.h` walks `PriorPairFrame`
  and calls `rgpot_lj_pair` per pair. The energy and the radial
  derivatives are the kernel's.

- A quadratic potential, energy and gradient, from a point, a gradient
  and a Hessian, with a switch that is one at the point and zero
  outside a radius. Endpoint Hessian estimates would then be a prior
  mean through `operator()` instead of a formula in this tree.

- EMT parameters for the elements in the Baker and Birkholz molecules.
  `EMTPot` is the Asap metal set. It is the wrong potential for those
  cells, so it is not the prior.

## rgmin and rgsaddle

No new entry. Hyperparameter fitting and the saddle step already go
through their public APIs. A co-kriging discrepancy that is itself a
GP is the existing regressor, not a second optimizer.
