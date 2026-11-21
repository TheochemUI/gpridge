# Spec for the benchmark runner: SCG curvature modes, default path against develop

Not run by the author. Rules: no timing or call benchmarks outside the benchmark runner.
Timing here is a record, not a gate: the default curvature modes run the
code develop runs, and the question is whether anything else they now pass
through costs measurable time.

* Base: the develop commit named in the handoff report (`BASE.txt`).
* Candidate: the series head named in the handoff report. The `exact` and
  `finite_difference` paths branch on one boolean that is false in both, and
  nothing on them builds, evaluates or allocates the NLML Hessian-vector
  product.
* Knob: `curvature_mode` (`ScgOptimizationSettings::curvature_mode`). Arms:
  1. base, `exact`
  2. base, `finite_difference`
  3. candidate, `exact`
  4. candidate, `finite_difference`
  5. candidate, `nlml_hessian_vector` (opt-in; for scale, not compared
     against a base arm)

## Build

```
CC=gcc CXX=g++ FC=gfortran meson setup build-bench \
    -Dwith_tests=true -Duse_hdf5=false -Dbuildtype=release
ninja -C build-bench benchmarks/bench_scg_curvature tests/test_vibrational_index_path
```

Same for the base in its own build directory. Serial:
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell
MKL_NUM_THREADS=1`, the process pinned to one core (`taskset -c 2`), CPU
frequency fixed. Record `lscpu`, the compiler version and the two commit
hashes with each result.

## Part A: arithmetic gate (before any timing)

Arms 3 and 4 against arms 1 and 2: the final hyperparameters of in-tree SCG
and rgmin SCG on the `bench_scg_curvature` fixture, and of a tied
pair-local fit, are bit-identical (compare `%a` prints; the handoff NOTES
give the probe used for the report). A difference stops the study.

## Part B: optimizer cost

```
taskset -c 2 build-bench/benchmarks/bench_scg_curvature \
    --benchmark_filter='BM_SCGOptimization/[01]/50|BM_EnergyAndGradient|BM_DirectionalCurvature' \
    --benchmark_repetitions=10 --benchmark_min_time=0.2s \
    --benchmark_enable_random_interleaving=true \
    --benchmark_format=json --benchmark_out=<arm>.json
```

for base and candidate, alternating the two binaries over at least six
process launches each. For arm 5 add
`BM_SCGOptimization/2/50|BM_NlmlHessianVector` to the candidate's filter
(the base binary has neither).

## Part C: the test the earlier revision timed out

`meson test -C build-bench --no-rebuild test_vibrational_index_path`, at
least six runs per tree, alternated, one test at a time; record the
reported duration of each run.

## Report

Per benchmark and arm: median real time, IQR, repetitions. Ratios
candidate/base for arms 3/1 and 4/2 with a bootstrap 95% CI over launches,
and the Part C medians with their spread. Expected: ratios whose CI
contains 1. Arm 5 against arm 4 is the price of the opt-in and is reported
for scale only.
