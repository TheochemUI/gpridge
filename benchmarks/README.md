# gpridge benchmarks

Two tracks:

1. One-shot driver scripts (`scripts/bench_*.sh`,
   `scripts/bench_compare.nim`) write summary tables to `bench_data/`.

2. ASV benchmarks (this directory) record the same metrics as a
   per-commit time series. `asv-spyglass compare` prints ratio tables;
   `asv publish` builds the HTML dashboard.

The search benchmarks call `gprd`. The standalone training and geometry
benchmarks call the C++ bindings directly. Match inputs, backend, thread
counts and timing boundaries when comparing their results.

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

## HPC scaling measurements

`bench_hpc_scaling.py` sets the process-wide library budget through
`set_linalg_threads`; `OMP_NUM_THREADS` and `EIGEN_NUM_THREADS` mirror that
setting for code initialized outside the library. Eigen and BLAS dense products
retain the library's single-thread policy; the budget controls the assembly
and grid teams. Grid measurements include Python callbacks and their GIL
overhead. The MAP fits select L-BFGS explicitly. Its measurements are:

| Metric | Measurement boundary |
|--------|----------------------|
| `TimeHyperparameterFit` | One fresh MAP GP model: initialization, hyperparameter setup, and the complete optimizer run. This includes derivative and trace-solve work, but is not a pure gradient-call timing. |
| `TimeARDGridSearch` | The production ARD lengthscale/noise search over a dense squared-exponential covariance callback. |
| `TimeBMAFit` | The production Bayesian-model-averaging likelihood fit over the same covariance family. Each repeat creates a new BMA object so posterior weights are not reused. |
| `TrackHyperparameterFitScaling` | Ratio of separately constructed one-thread and N-thread complete MAP fits. |
| `TimeDistanceComputation` | The native inverse-pair-distance matrix for all requested configuration pairs, including output allocation. |
| `TrackDistanceScaling` | The same distance-matrix call divided by the number of configuration pairs, in microseconds per pair. |

The grid benchmarks use one lengthscale dimension. `ARDGridSearch` searches
independent lengthscales for one or two pair types; for more pair types it
searches a common lengthscale and returns it for each type. Its reserved
`n_refine` argument adds no refinement passes. BMA grid limits use log10
units, while its covariance callback receives positive lengthscales and
noise variances in linear units. The callback returns a covariance without
observation noise, which the production likelihood and prediction add.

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

## PET-MAD curvature benchmark

The d016 benchmark uses committed positions and orientation, a generated
Cap'n Proto configuration, and the PET-MAD s v1.5.0 model. Prepare the generated
inputs with the `petmad-assets` environment:

```bash
pixi run -e petmad-assets prepare-petmad-assets
```

On a build host, activate the `scalapack` environment through Pixi and build
the Eigen and ScaLAPACK variants. Each command configures and compiles `gprd`:

```bash
pixi run -e scalapack bash scripts/setup_petbuild.sh eigen
pixi run -e scalapack bash scripts/setup_petbuild.sh scalapack
```

The binaries are `build/petmad-eigen/gprd` and
`build/petmad-scalapack/gprd`. Existing builds can be selected with
`GPR_PETMAD_EIGEN_BUILD_DIR` and `GPR_PETMAD_SCALAPACK_BUILD_DIR`; provide their
runtime library environment when they were built by another recipe.
`RGSADDLE_LIBRARY` selects the post-convergence index test on the linked
librgsaddle. For SLATE, provide its installed prefix in `CMAKE_PREFIX_PATH`
and use `setup_petbuild.sh slate`.

The shell driver and ASV benchmark use the same command construction. This
runs exact curvature with two MPI ranks and one thread per rank:

```bash
pixi run -e scalapack bash scripts/run_petmad_bench.sh exact 2 scalapack map
```

The final line has the form `PET-MAD timing: elapsed_s=... wall_s=...` after the
solver log. Both timings are seconds. MPI ranks are bound to cores; request at
least as many allocated cores as ranks. `finite_difference` selects the other
curvature calculation. The ASV class uses Eigen at one rank and ScaLAPACK at
larger rank counts, so that mixed-backend comparison is not a strong-scaling
measurement. Use the same backend for every rank count in a scaling study.

## Regression rules

`asv continuous -f 1.05` flags any benchmark slower by >5%. The CI
workflow under `.github/workflows/ci_benchmark.yml` runs this on PRs
and fails on any flag. Add new scenarios as classes following the same
`_ModesBase` / `_OmpModesBase` pattern.

## Installed GP backend measurements

`bench_gp_backend.py` measures complete C++ GP fits, mean predictions and
predictive variances through an installed Python package. It constructs
deterministic four-atom observations from pair springs, including their
Cartesian energy gradients. It uses MAP inference with L-BFGS and the
default optimizer stopping settings.

Run in a CPU or GPU allocation with the selected backend installed in the
Python environment. The backend check rejects a different build:

```bash
python -I benchmarks/bench_gp_backend.py \
    --expected-backend eigen --threads 1 --output /tmp/gp-eigen.json
```

For a cuSOLVER build, select `--expected-backend cusolver` and a separate
output file. Each size has one recorded warm-up fit followed by three
measured fits. Defaults cover 8, 16, 32, 64 and 128 geometries; `--sizes`
and `--repetitions` select another measurement matrix. The `joint_rows`
field counts energy and Cartesian-gradient observations before any
compression.

The JSON retains every input, query, predicted energy, gradient and
variance, each timing and the optimizer failure flag. Fit timing includes
configuration, covariance construction and hyperparameter optimization.
Mean and variance predictions are timed separately. Compare prediction
differences and optimizer status with the timings; a faster unsuccessful
fit does not establish a useful backend speedup. Complete saddle-search
acceptance is measured by the molecular campaign.

## Gate of the learning potential

`bench_active_gp_gate` measures what the gate of the learning potential
(`gpr/potentials/ActiveGP.h`) costs and what it admits. It records relaxations
of a true surface, replays them through the potential in the same order, and
compares every answer of the model with the oracle:

```bash
meson compile -C builddir bench_active_gp_gate
OMP_NUM_THREADS=1 ./builddir/benchmarks/bench_active_gp_gate cuh2 gate 1
OMP_NUM_THREADS=1 ./builddir/benchmarks/bench_active_gp_gate al7 bound
```

Run it from the source root, because the copper slab is read from
`tests/reference`. `gate` prints the oracle calls and the force errors of the
answers when the gate reads the energy, the force components, or one after the
other, at the given multiple of the noise or at five of them. `bound` prints
the error of the model over the whole path after equal numbers of oracle calls
when an upper bound keeps rows out of it. `cuh2` is H2 over the frozen Cu(110)
slab of the test suite, `al7` a free cluster of seven aluminium atoms, and the
`-far` paths start from twice the displacement. The numbers behind the default
gate are in [the ASE and eOn guide](../docs/orgmode/howto/ase_eon.org).

## See also

- `eOn/benchmarks/bench_eonclient.py` -- pattern this is modelled on.
- `scripts/bench_modes.sh` -- shell driver that produces the summary
  tables.
