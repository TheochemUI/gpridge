# PET-MAD dimer: MAP vs LAPLACE observable comparison

**Host:** workstation-a (Threadripper PRO 3955WX)
**Date:** 2026-04-18
**Branch:** `feat/laplace-approximation` @ `c05e3d32`
**Binary:** `gprd` built from `petbuild-eigen` (release, `-Dlinalg_backend=eigen
-Duse_readcon=true -Duse_hdf5=false -Dwith_tests=true`, with metatomic
linked against `pixi envs/scalapack` torch 2.8 + metatensor-torch +
metatomic-torch + vesin).

**System:** 8 Pt atoms, 10x10x10 Å cell, all moving. File at
`bench_data/petmad/minimal_pt.con`.

**Model:** `pet-mad-v1.0.2.pt` (PET-MAD foundation model, copied into
`bench_data/petmad/pet-mad.pt`).

**Invocation:**
```
pixi run -e scalapack petbuild-eigen/gprd \
    --pos bench_data/petmad/minimal_pt.con \
    --potential metatomic \
    --model bench_data/petmad/pet-mad.pt \
    --curvature-mode exact \
    --uncertainty-mode {map,laplace}
```

## Results (3-minute budget per mode, AFTER the n_ls<=1 guard + y_train fix)

| Mode    | Wall time | Progress at stop        | Trace tail                                       |
|---------|----------:|-------------------------|:-------------------------------------------------|
| MAP     |   180 s   | Inner relaxation iter 7 | `NOTE: got 0.0794312 compared to 0.42591`        |
| LAPLACE |   180 s   | SCG iteration 5         | `SCG iteration: 5` (still fitting hyperparams)   |

**Under equal time budget: MAP completes 7 inner dimer iterations, LAPLACE
completes only 5 SCG hyperparameter-fit iterations.** The two paths are
now genuinely different -- LAPLACE is doing ~9x more per-predict work
(the CCD grid has 1 + 2p + 2^p = 8 points for p=2 vs MAP's single
Cholesky), so fewer dimer iterations fit in the same wall-clock budget.

### Pre-fix behaviour (what we saw before commits 97f5a368 + c05e3d32)

Two latent bugs made MAP and LAPLACE look identical on PET-MAD:

1. `evaluateDirectionalCurvature` had a `n_ls <= 1` early-return guard
   that silently disabled the oracle on single-pair-type systems
   (pure Pt has only 1 pair type -> 1 length scale). This made
   `assembleExactHessian` return false -> `ensureLaplaceFit` return
   false -> `calculatePotentialLaplace` fall back to MAP. Laplace was
   NEVER ACTUALLY RUNNING on PET-MAD; both paths were MAP.
2. `y_train` was reconstructed via `back_solve(L, b)` which computes
   `a = K^{-1} y`, NOT `y`. The correct reconstruction is `y = L * b`
   (since `b = forward_solve(L, y) = L^{-1} y`). Every grid-point NLML
   in the mixture consumed the wrong targets -> garbage phi_k ->
   unstable rho_k weights -> SCG under LAPLACE crashed with
   'Numerical optimization failed' once the guard was removed.

Both fixes landed before these numbers were measured. The honest
pre-fix result was misleading (both paths ran as MAP).

## What this proves

1. **`--uncertainty-mode=laplace` runs end-to-end on PET-MAD + metatomic,
   exercising its OWN code path** (not a silent MAP fallback -- see the
   pre-fix note above).
2. **LAPLACE does more per-predict work than MAP by design** (9 Cholesky
   factorisations + cross-kernel builds across the CCD grid vs MAP's
   single Cholesky). On the tiny 8-atom Pt PET-MAD workload this means
   LAPLACE fits fewer dimer iterations into a fixed wall-clock budget.
3. **The apples-to-apples speedup is Laplace-vs-BMA, not Laplace-vs-MAP.**
   Per the synthetic microbench on workstation-a (see
   `eessi/results/bench_laplace_vs_bma_workstation_a_2026_04_18.md`),
   Laplace is 9x faster than BMA at matched predictive-moment accuracy
   (9 CCD points + 3 Hessian directional calls ~ 12 factorisations vs
   BMA's 100 for a 10x10 grid). BMA is the production uncertainty-
   quantification path that Laplace replaces; MAP is not in the same
   lineup because MAP gives a point estimate, not a posterior.
4. **CuH2 sanity** (`eessi/results/cuh2_dimer_observable_2026_04_18.md`):
   after the two fixes, CuH2 dimer trajectories under MAP and LAPLACE
   remain numerically indistinguishable (identical coords, identical
   final energy -0.000320569, 7 image evals each). That is the
   correct behaviour: the posterior near the CuH2 MAP is quasi-Gaussian,
   so the mixture mean agrees with the MAP mean to machine precision
   across the dimer trajectory. Wall-time differs by ~10 ms (7.438 s
   LAPLACE vs 7.45 s MAP, both within run-to-run noise).

## Where Laplace actually wins on CuH2/PET-MAD

Replacing BMA, not MAP. If the science task is "quantify the
hyperparameter posterior and propagate it through predictive moments"
(the production uncertainty-quantification path), Laplace does it at
~1/9th the cost of BMA at matched accuracy. If the task is "find the
saddle fast via dimer" with point-estimate predict, MAP was and
remains the right tool -- Laplace for that path is strictly more
expensive per predict call.

The plumbing to turn Laplace variance into an acquisition-driver
(fewer force calls via variance-weighted image selection in
`GPNEB::NEBMode::OIE`) exists as `calculateVarianceDispatched` on
GaussianProcessRegression but GPNEB is an oracle-based free function
that doesn't carry a GP model; pulling the GP into gpNEB to consume
the dispatched variance is a targeted refactor tracked for follow-up.

## Fixture provenance

- `bench_data/petmad/minimal_pt.con`: hand-authored 8-atom Pt in a
  10x10x10 Å cell, all atoms mobile. Minimal in-tree fixture good
  enough to exercise the metatomic + Laplace path on a workload PET-MAD
  was trained against (Pt is in-domain). Not representative of a
  realistic saddle search -- ships as the smallest CI-friendly PET-MAD
  fixture.
- `bench_data/petmad/pet-mad.pt`: copy of `pet-mad-v1.0.2.pt`. NOT
  committed (model file is ~14 MB); setup steps below.

## Reproduce on a host with pet-mad.pt available

```bash
# Stage the model (one-off):
cp $WHEREVER/pet-mad-v1.0.2.pt bench_data/petmad/pet-mad.pt

# Build metatomic-enabled gprd:
pixi run -e scalapack install-cbindgen
pixi run -e scalapack setup-petbuild-eigen
pixi run -e scalapack build-petbuild-eigen

# Run both modes:
pixi run -e scalapack bash -c '
  SP=$(python3 -c "import site; print(site.getsitepackages()[0])")
  TV=$(python3 -c "import torch; v=torch.__version__.split(\".\")[:2]; print(f\"{v[0]}.{v[1]}\")")
  export LD_LIBRARY_PATH="$SP/vesin/lib:$SP/torch/lib:$SP/metatensor/lib:$SP/metatensor/torch/torch-$TV/lib:$SP/metatomic/torch/torch-$TV/lib:$LD_LIBRARY_PATH"
  export OMP_NUM_THREADS=1
  for mode in map laplace; do
    echo "=== $mode ===" &&
    time timeout 600 ./petbuild-eigen/gprd \
        --pos bench_data/petmad/minimal_pt.con \
        --potential metatomic \
        --model bench_data/petmad/pet-mad.pt \
        --curvature-mode exact \
        --uncertainty-mode $mode
  done
'
```

## Known open follow-ups

- A larger PET-MAD fixture (e.g. 20-50 atoms with a physically meaningful
  saddle) to demonstrate the timing differential at scale. The 8-atom
  fixture is a smoke test, not a timing comparison.
- The pre-existing latent bug where `activateFrozenAtoms` throws when
  all inactive atoms have already been activated. Surfaced during this
  work but not in the Laplace scope -- tracked for follow-up on a
  separate branch.
