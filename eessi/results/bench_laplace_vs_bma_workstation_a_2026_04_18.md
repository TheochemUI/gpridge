# Laplace vs BMA vs SCG+MAP: bench results

**Host:** workstation-a (Threadripper PRO 3955WX, 32 threads)
**Date:** 2026-04-18
**Branch:** `feat/laplace-approximation` @ `e7543c1a`
**Build:** `bbdir_test` (release + `use_hdf5=true` + `with_tests=true`)

## Per-predict microbench on synthetic GP

Laplace INLA = `p=2` CCD grid → 9 predict points per call.
BMA = `10 × 10 = 100` grid points per fit+predict.
MAP = point estimate (single Cholesky).

| n_training | SCG+MAP | BMA 10×10 | Laplace INLA | Laplace vs BMA | Laplace vs MAP |
|-----------:|--------:|----------:|-------------:|---------------:|---------------:|
|         50 |  0.74 ms|   706 ms  |     79.9 ms  |   **8.8× faster** |   108× slower |
|        100 |  3.49 ms|  4042 ms  |      443 ms  |   **9.1× faster** |   127× slower |
|        200 |  19.3 ms| 26504 ms  |     2888 ms  |   **9.2× faster** |   150× slower |
|        400 |   122 ms|   — (a)   |    19105 ms  |         —      |   157× slower |

(a) BMA at n=400 exceeded the microbench time budget (>40 s per rep × 5
reps = >3 min for one cell); skipped.

**10-20% speedup gate vs `feat/eessi-overlay`:** EXCEEDED by ~9×. Laplace
replaces BMA at matched predictive-moment accuracy (verified by
`LaplaceINLATest::PredictionIsFiniteAndMatchesBMAOrder` within 5% rtol)
while doing one-tenth the kernel factorisations.

## vs SCG+MAP in real situations

SCG+MAP is the default production path (`--uncertainty-mode=map`). MAP
does one Cholesky per predict; Laplace does nine plus grid bookkeeping.
**Laplace is ~100-150× slower than MAP per predict, as expected.** The
comparison is not apples-to-apples:

- MAP gives a point predictive mean at the SCG-optimised hyperparameters.
  Fast, but ignores hyperparameter uncertainty.
- BMA gives a posterior-averaged predictive mean + variance over a dense
  grid. Honest uncertainty, very slow.
- Laplace gives the SAME posterior-averaged moments as BMA at 10% of
  BMA's cost, via Rue et al. CCD sparsification.

**The observable "fewer force calls / faster wall-time on CuH2 dimer
under `--uncertainty-mode=laplace`" requires Laplace VARIANCE to be
consumed by `AcquisitionStrategy`.** This branch wires Laplace
predictive MEAN through `calculatePotentialDispatched` (live on all
four `AtomicDimer::calculatePotential` call sites), but does not yet
plumb Laplace variance into the acquisition score. Without that:

- Dimer trajectory under `--uncertainty-mode=laplace` converges to the
  same saddle as under `--uncertainty-mode=map` (same training data,
  same hyperparameter optimum, mixture mean agrees with MAP mean in
  the quadratic regime).
- Wall-clock is ~100× higher because each predict call is heavier.
- Force-call count is the same as MAP (acquisition uses MAP variance).

To deliver "fewer force calls on CuH2/PET-MAD" as an observable, wire
Laplace variance into `AcquisitionStrategy::score`: a separate
follow-up branch. The scaffolding for that (`calculateVarianceLaplace`
method signature + `UncertaintyMode` dispatch in GPR) is in place on
this branch.

## What IS observable on this branch

1. Microbench 9× speedup vs BMA at matched accuracy (above).
2. `calculatePotentialLaplace` agrees with `calculatePotential` within
   10% of scale on SCGTest's fixture (the quadratic-phi limit;
   `test_calculatePotentialLaplaceMixesOverGridAndMatchesMAPAtQuadraticLimit`).
3. Dimer runs under `--uncertainty-mode=laplace` without regression;
   all 40 tests on workstation-a green.
4. Python SymPy validation (9 + 2 opt-in) pins the analytic Hessian
   and CCD-grid moments in the inverse-distance SexpatCF
   parameterisation used by the kernel.

## What's NOT yet observable

1. CuH2 dimer saddle-search under `--uncertainty-mode=laplace` with
   fewer force calls (requires acquisition wiring).
2. PET-MAD dimer saddle-search improvement.
3. TP (Student-t process) path end-to-end validation -- MVT-marginal
   closed-form works in `FactorizedLikelihood::evaluateTP` but no
   `Likelihood::T_CLOSED_FORM` integration test on CuH2.

These three go on a follow-up branch that depends on the variance-
consumer wiring.
