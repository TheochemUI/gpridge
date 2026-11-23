# Cheap-potential prior means

GPRidge can train a GP on the difference between an oracle and an existing
lower-cost potential:

\[
y_\Delta = y_\mathrm{oracle} - \rho y_\mathrm{cheap}.
\]

The same convention is used for energies and Cartesian gradients. Prediction
adds the scaled cheap energy and gradient back. This is a prior mean, not an
additional oracle call, so cheap evaluations do not increment the expensive
potential-call counter.

This follows the universal-potential prior strategy of Pitfield, Christiansen
and Hammer, *Phys. Chem. Chem. Phys.* (2025), arXiv:2507.18485.

The cheap surface is a `pot::PotentialWrapper`. Consequently every potential
already reachable through `pot::EnginePotential` can be used without another
potential implementation, including UMA, PET-MAD, metatomic and tblite.
Loading or selecting an unavailable engine is an error; there is no fallback
to a zero or ZBL mean.

## Scale and curvature

By default, the Kennedy--O'Hagan scale \(\rho\) is fitted from the joint
energy/gradient training rows before the residual GP hyperparameters are
fitted. The GP's constant energy intercept is profiled out of the energy rows,
so arbitrary energy zeros do not bias the scale; gradients need no intercept.
A caller can instead supply a finite fixed value. ZBL, the Teng Morse force
field, and a cheap-potential prior are mutually exclusive; the most recently
enabled mode is the selected one.

Prior curvature is exposed as a Hessian action. An engine-provided analytic
Hessian-vector product is used when available. Otherwise GPRidge takes a
central difference of cheap-potential gradients along each normalized
direction, using a default displacement of `1e-4` Angstrom. The step is
configurable and must be finite and positive.

## APIs

In C++, call `GaussianProcessRegression::setCheapPotentialPriorMean` with a
shared `PotentialWrapper`. Its optional arguments are the initial/fixed scale,
whether that scale is fixed, and the finite-difference step.

The Python low-level binding accepts the same wrapper:

```python
from gpr_optim import GaussianProcessRegression, PotentialWrapper

def harmonic(positions, atomic_numbers, forces, box):
    del atomic_numbers, box
    forces[:] = -positions
    return 0.5 * float((positions**2).sum())

cheap = PotentialWrapper(harmonic)
gp = GaussianProcessRegression()
gp.set_cheap_potential_prior_mean(
    cheap, rho=None, finite_difference_step=1.0e-4
)
```

`rho=None` fits the scale. The high-level `GaussianProcess` constructor exposes
the corresponding `cheap_potential`, `cheap_prior_rho`, and
`cheap_prior_fd_step` arguments.

C ABI 1.20 appends `cheap_prior_potential`, `cheap_prior_rho`, and
`cheap_prior_fd_step` to the model, NEB, and dimer configuration structures.
`cheap_prior_rho = NaN` requests a fitted scale; a finite value fixes it. The
R, Julia, and Fortran declarations preserve the same appended field order.
Current headers route the three defaults calls to their `_v20` symbols.
The unsuffixed symbols retain their frozen prefix return sizes so callers
compiled against ABI 1.17 and earlier are not overwritten.
