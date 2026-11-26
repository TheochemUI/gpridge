# GP surface usability audit

Audit base: `origin/develop` at `13360f2229baed46b14b3fb548ddfee9477e2bc8`.

## Direct training

`gpr_optim.gp.GaussianProcess` is the user-facing trained model.

- `observe(atoms)` reads energy and forces from an ASE calculator.
- `observe(atoms, energy=..., forces=...)` and
  `add_evaluated_observation(...)` accept values the caller already has.
- `fit(atoms_list)` adds optional evaluated configurations and trains.
- `fit_from_atoms(atoms_list)` is an alias for that common path.
- `to_observation()` exposes the core training arrays. Its force channel is
  `Observation.G`, the energy gradient, so it has the opposite sign from ASE
  forces.

The API already validates atom order, atomic numbers, periodic axes, and the
fixed periodic cell. It stores positions, energies, and gradients on the
Python model and rebuilds the C++ model on each fit.

Before this slice, the stored Python lists were private. There was no
force-sign-safe training-set report.

## Getting the GP after a search

The class-based search APIs take a `GaussianProcess` supplied by the caller.
`GPNEB.gp`, `GPNEBSession.gp`, and `GPDimer.gp` keep that same object. They do
not copy it. `GPNEBSession.compute(..., fit_gp=True)` and `GPDimer.run()` refit
the shared object after observations have been added.

`GPNEBSessionResult` at the audit base contains scalar search results and the
raw NEB results, but not the GP. The low-level `GPNEBResult` also has no model
accessor. A caller can retain the GP passed to the driver. The parallel search
result work can add the same object to its result without a surface/search
dependency: this slice only consumes the model object.

`AtomicDimer.get_gpr_model()` exposes the low-level C++ GP used inside a dimer.
`GPDimer` uses it to apply configuration, then refits the shared
`GaussianProcess`. The low-level object alone does not carry the Python ASE
template or the Python-owned training arrays.

## Prediction and inspection at the audit base

`GaussianProcess` already provides:

- `predict(atoms)` for energy and ASE forces;
- `predict_with_uncertainty(atoms)` for energy, force, energy variance, and
  per-force-component variance;
- `uncertainty(atoms)` and `get_variance(atoms)` for energy variance;
- `predict_batch(...)`;
- `predict_hessian(atoms)` and `predict_hessian_action(atoms, direction)`;
- `prediction_factors(...)`, `prediction_supported(...)`,
  `fit_iterations`, `fit_stop_reason`, and the RFF selection report.

The object already inherits ASE `Calculator`, so `atoms.calc = gp` works.
There was no explicit `as_calculator()` handoff and no position-array surface
vocabulary such as `energy(x)` or `forces(x)`.

The C++ core exposes fitted length scales, signal variance, likelihood noise,
jitter, optimizer status, and posterior weights. The user-facing class did
not assemble these into inspection reports. Model serialization is not
implemented in the C++ core or Python class, so this slice does not claim
save/load support.

## rgpot integration at the audit base

rgpot's native interface is `rgpot::PotentialBase`. Implementations normally
derive from `rgpot::Potential<Derived>` and implement `forceImpl(ForceInput,
ForceOut)`. `ForceOut` carries energy, forces, and one variance value.
`PotCaps` reports concurrency and batching.

rgpot `ExternalPot` is not a general registration API. It contains the
LAMMPS, GROMACS, and OpenMM constructors and their engine ABI. Using it for a
GP would incorrectly duplicate rgpot's potential machinery.

GPRidge already had `pot::GprMeanPotential`. It evaluated a trained model and
could produce GPRidge's `PotentialWrapper`, but it did not implement
`rgpot::PotentialBase`. The Python bridge already accepted an rgpot
`PotentialBase` or any callable with the rgpot signature
`(positions, atomic_numbers, cell) -> (energy, forces, variance)`.

This slice makes `GprMeanPotential` an rgpot potential directly. The adapter
therefore uses rgpot's own interface and remains usable by consumers that
take `PotentialBase`. The Python `as_rgpot()` object follows the same call
contract. Its `forceImpl` fills rgpot's energy, force, and variance fields,
and its `hessianVectorImpl` routes rgpot's analytic Hessian-action concept to
the fitted GP. It reports process-serial reentrancy because GP prediction
updates model workspaces.

The integration path is in-process:

1. retain the `GaussianProcess` returned by or passed to a search;
2. call `gp.as_rgpot()` in Python, or construct `pot::GprMeanPotential` from
   the trained `GaussianProcessRegression&` in C++;
3. pass that object to the existing rgpot, rgmin, rgsaddle, or eOn-facing
   consumer that accepts an rgpot potential.

The Python model caches its rgpot adapter. Refitting the model retargets that
adapter to the replacement C++ posterior and advances its surface epoch, so a
consumer that retained the adapter does not evaluate an earlier fit.

No dynamic loader name is added. rgpot's factory contains constructors for
known persisted backends, while GPRidge has no trained-model serialization
to give a new process. A cross-process plugin would first need a stable GP
model format. The in-process adapter does not reimplement factory, cache,
batch, Hessian-action, or minimizer machinery.

The vendored rgmin source has an ASE-compatible Python optimizer, but the
GPRidge build does not install rgmin's Python extension. The tutorial
therefore runs ASE FIRE. Setting the GP calculator on the atoms is the same
handoff that rgmin's ASE-compatible optimizers consume when rgmin is installed
as a Python package.

## rgpot feature request

`ForceOut::variance` is one scalar channel. It can carry the GP energy
variance, which is what this adapter does. There is no standard channel for
the per-component force variance already available from GPRidge.

A generic rgpot extension should add an optional `UncertaintyOut` result
rather than a GPRidge-specific method. It would contain
`double energy_variance` and an optional `double* force_variance` with
`3 * nAtoms` entries. A virtual
`bool uncertainty(const ForceInput&, UncertaintyOut*) const` method would
fill it.

The default should return `false`. Capability metadata should state whether
energy and force variance are available. Batch uncertainty should use the
same output structure per system. Existing `ForceOut::variance` can remain
for compatibility.
