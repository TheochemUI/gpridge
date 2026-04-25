# gpr_optim benchmarks

Two tracks:

1. One-shot driver scripts (`scripts/bench_*.sh`,
   `scripts/bench_compare.nim`) write summary tables to `bench_data/`.

2. ASV benchmarks (this directory) record the same metrics as a
   per-commit time series. `asv-spyglass compare` prints ratio tables;
   `asv publish` builds the HTML dashboard.

Both call the same `gprd` binary, so the two outputs agree on absolute
numbers.

## ASV layout

```
asv.conf.json                         project config (existing-env, HEAD-only)
benchmarks/
  __init__.py                         marker
  bench_gpr.py                        legacy CuH2 dimer + GP training
  bench_petmad.py                     PET-MAD-specific scenarios
  bench_uncertainty_modes.py          paper headline: (mode, np) matrix
  bench_hpc_scaling.py                np scaling on the synthetic kernel
```

`bench_uncertainty_modes.py` covers SCALAPACK / MPI; the OMP / Eigen
matrix lives in `bench_uncertainty_modes_omp.py`. Both parametrise on
`(mode, np-or-omp)` and emit, per parametrisation:

| Metric              | Source                                       |
|---------------------|----------------------------------------------|
| `time_dimer`        | wall clock of the gprd subprocess            |
| `peakmem_dimer`     | RSS via asv's resource tracker               |
| `track_force_calls` | parsed `total number of image evaluations:`  |
| `track_endpoint`    | converged endpoint energy (eV)               |

Modes covered: `{map, laplace, svgd, bma}` on PET-MAD,
`{map, svgd, bma}` on CuH2. EB is not benched (after the iter-0
freeze fix in commit c5312459 it matches MAP on the predict path).
CuH2 LAPLACE is also not benched (the second-order TCOV correction
wanders on small data).

## Running

The asv pipeline lives in the `bench` pixi env (composes `scalapack`
so `gprd` + its torch/metatensor runtime are on PATH).

```bash
pixi run -e bench asv-machine          # one-time: asv machine fingerprint
pixi run -e bench asv-run              # benchmarks for HEAD
pixi run -e bench asv-compare-main     # ratio table HEAD vs main
pixi run -e bench asv-publish          # build .asv/html
pixi run -e bench asv-preview          # local server on :8080
```

Shell-script driver for the summary table:

```bash
pixi run -e bench asv-modes            # writes bench_data/modes/summary.txt
```

## Regression rules

`asv continuous -f 1.05` flags any benchmark slower by >5%. The CI
workflow under `.github/workflows/ci_benchmark.yml` runs this on PRs
and fails on any flag. Add new scenarios as classes following the same
`_ModesBase` / `_OmpModesBase` pattern.

## See also

- `~/Git/Gitlab/obsidian-notes/Software/GPOptim/ASV_Benchmarking.org` --
  asv config, asv-spyglass quirks, invocations.
- `eOn/benchmarks/bench_eonclient.py` -- pattern this is modelled on.
- `scripts/bench_modes.sh` -- shell driver that produces the summary
  tables.
