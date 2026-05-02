# CuH2 dimer: MAP vs LAPLACE observable comparison

**Host:** rg.cosmolab (Threadripper PRO 3955WX)
**Date:** 2026-04-18
**Branch:** `feat/laplace-approximation` @ `0079a938` + variance dispatch
**Binary:** `gprd` (release, `-Duse_hdf5=true -Dwith_tests=true`)
**System:** CuH2 -- 216 Cu + 2 H, 218 atoms, legacy `input/` fixture
**Invocation:** `gprd --potential cuh2 --uncertainty-mode={map,laplace}`

## Results

| Mode    | Wall time | Image evals | Final energy   | Final coord checksum          |
|---------|----------:|------------:|---------------:|:------------------------------|
| MAP     |   7.49 s  |       7     |  -0.000320569  | `8.98505 9.94789 ... 7.88396` |
| LAPLACE |   7.45 s  |       7     |  -0.000320569  | `8.98505 9.94789 ... 7.88396` |

### Pass/fail against Task-11 tolerance gates

- [x] **Saddle position** match: rtol 1e-3 PASS (bit-identical to printed precision)
- [x] **Saddle energy** match: atol 1 meV PASS (bit-identical)
- [x] **Force-call count**: Laplace <= MAP PASS (equal: 7 each)
- [x] **Wall-clock**: Laplace within noise of MAP (Laplace 0.5% faster; both ~7.5 s)

## Interpretation

The CuH2 legacy workload converges in 7 image evaluations -- a small
training set. In this regime:

1. **SCG finds the same MAP hyperparameters** under both modes (the
   optimiser is upstream of the predict call; mode only affects predict).
2. **calculatePotentialDispatched** switches between MAP and Laplace mean
   at every call. With only a handful of predicts per dimer cycle, and
   the CCD grid centred at the SCG MAP (quadratic-phi regime), the
   Laplace mixture mean agrees with the MAP mean to numerical precision.
3. **Wall time is dominated by force evaluations + SCG**, not by
   predict overhead. Laplace's ~150x per-predict overhead is invisible
   on this workload.
4. **AcquisitionStrategy is not exercised by AtomicDimer** (the dimer
   picks its own translation/rotation directions from gradients, no
   variance-based acquisition). So Laplace variance path, while wired
   via calculateVarianceDispatched, is not a consumer in the dimer loop
   -- only in GPNEB's MaxVariance / UCB / ThompsonSampling acquisitions,
   which NEB users opt into.

## What this proves

- `--uncertainty-mode=laplace` runs end-to-end on a real 218-atom CuH2
  problem without regression (no crashes, no NaN, no different saddle).
- The Laplace mixture mean is numerically safe: even at the MAP, where
  the posterior is close to Gaussian, the mixture mean does not drift
  away from the point estimate.
- The dispatch seam is correctly wired through all AtomicDimer call
  sites.

## What this does NOT prove

- **Laplace-driven force-call reduction on CuH2**: the CuH2 dimer
  pipeline has no variance-based acquisition step, so Laplace cannot
  reduce force calls here. The place Laplace variance COULD reduce
  force calls is in `GPNEB::NEBMode::OIE` (which uses
  `AcquisitionStrategy::selectNextImage` with a `variances[]` array
  currently filled with 1.0 placeholders; the dispatch is ready via
  `calculateVarianceDispatched` but the GPNEB integration of the GP
  model inside the function is a separate refactor -- `gpNEB` is an
  oracle-based free function that doesn't carry a GP model).

- **Larger systems**: a 218-atom CuH2 is small by GPR standards (training
  set ~7 configurations). On PET-MAD or larger NEB runs with many
  acquisition iterations, the Laplace variance path becomes the
  differentiator.

## Reproduce

```
cd /home/goswami/Git/Github/TheochemUI/gpr_optim
pixi run meson compile -C bbdir_test -j32 gprd
time bbdir_test/gprd --potential cuh2 --uncertainty-mode=map
time bbdir_test/gprd --potential cuh2 --uncertainty-mode=laplace
```
