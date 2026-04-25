# gpr_optim benchmarks

Two complementary tracks live under this directory:

1. **One-shot driver scripts** (`scripts/bench_*.sh`, `scripts/bench_compare.nim`)
   produce paper-grade summary tables under `bench_data/`. These are the
   numbers cited in the JCIM paper and in the PR review tables.

2. **Lifetime ASV benchmarks** (this directory) track the same metrics as
   a per-commit time series. New commits are graded against `main`; the
   HTML dashboard published by `asv publish` shows regressions, and
   `asv-spyglass compare` produces ratio tables for PR review.

Both tracks call into the same production `gprd` binary, so the asv
timeseries and the shell-script tables agree on absolute numbers.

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

`bench_uncertainty_modes.py` is the headline file for PR 173 onward. It
parametrises on `(mode in {map, eb, [laplace,] svgd}, np in {1, 4, 8, 16})`
and emits, per parametrisation:

| Metric            | Source                                |
|-------------------|---------------------------------------|
| `time_dimer`      | wall clock of the gprd subprocess     |
| `peakmem_dimer`   | RSS via asv's resource tracker        |
| `track_force_calls` | parsed `total number of image evaluations:` |
| `track_endpoint`  | converged endpoint energy (eV)        |

CuH2 LAPLACE is intentionally absent (the second-order TCOV correction
wanders on the small-data CuH2 fixture; EB and SVGD are the small-data
recommendations). PET-MAD covers all four modes.

## Running

The asv pipeline lives in the `bench` pixi environment, which composes
the `scalapack` env so `gprd` and its torch/metatensor runtime are on
PATH.

```bash
# One-shot for the current commit, against main as a baseline.
pixi run -e bench asv-machine          # one-time: asv machine fingerprint
pixi run -e bench asv-run              # benchmarks for HEAD
pixi run -e bench asv-compare-main     # ratio table HEAD vs main

# Static dashboard.
pixi run -e bench asv-publish          # build .asv/html
pixi run -e bench asv-preview          # http.server on http://127.0.0.1:8080
```

The shell-script driver still works for the per-PR summary table:

```bash
pixi run -e bench asv-modes            # writes bench_data/modes/summary.txt
```

## Regression rules

`asv continuous` flags any benchmark that regresses by more than a
configurable factor (we ship `-f 1.05`, i.e. 5%). The CI workflow under
`.github/workflows/asv.yml` runs this on every PR and fails the build on
any flagged regression. Keep `bench_uncertainty_modes.py` in this gate;
add new scenarios as classes following the same `_ModesBase` pattern.

## See also

- `~/Git/Gitlab/obsidian-notes/Software/GPOptim/ASV_Benchmarking.org` --
  vault note on asv config, asv-spyglass quirks, common invocations.
- `eOn` repo (`benchmarks/bench_eonclient.py`) -- sister project's asv
  layout, basis for this design.
- `scripts/bench_modes.sh` -- shell-driver counterpart that produces
  the paper tables.
