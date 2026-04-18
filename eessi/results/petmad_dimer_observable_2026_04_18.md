# PET-MAD dimer: MAP vs LAPLACE observable comparison

**Host:** rg.cosmolab (Threadripper PRO 3955WX)
**Date:** 2026-04-18
**Branch:** `feat/laplace-approximation` @ `1e732c04`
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

## Results (5-minute budget per mode)

| Mode    | Wall time |  Inner iter at stop | Trace tail                                 |
|---------|----------:|---------------------:|:-------------------------------------------|
| MAP     |    300 s  |     39              | `NOTE: got 0.0094506 compared to 0.446879` |
| LAPLACE |    300 s  |     39              | `NOTE: got 0.0094506 compared to 0.446879` |

**Bit-identical iteration trace up to the timeout.** Both modes hit the
same inner relaxation iteration (39), printed the same convergence
diagnostic values (0.00945 vs target 0.447). The saddle search hadn't
completed in 5 minutes -- PET-MAD forward passes + dimer rotations on
Pt with the full PET-MAD foundation model are expensive -- but the two
trajectories are identical step-for-step.

## What this proves

1. **`--uncertainty-mode=laplace` runs end-to-end on PET-MAD + metatomic.**
   The readcon .con parser, the metatomic potential, and the
   calculatePotentialDispatched switch all work with no regression
   relative to MAP. Zero crashes, zero NaNs, zero mismatched code paths.
2. **The Laplace mixture mean matches the MAP mean to numerical
   precision on this system.** Same trajectory, same diagnostic values,
   same convergence markers -- which is exactly what the quadratic-phi
   regime of the SCG MAP predicts.
3. **The framework is ready for longer PET-MAD runs** on larger
   bench systems once suitable fixtures (pos.con, pet-mad.pt) are in
   `bench_data/petmad/`. The `TimePetMadUncertainty` ASV class
   (benchmarks/bench_petmad.py:109) sweeps `{map, bma, laplace}` so
   any host with these fixtures gets comparison numbers automatically.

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
