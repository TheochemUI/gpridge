# Radial posterior-mean HVP and Hessian: wall-clock timings

Serial timings of the exact GP posterior-mean Hessian-vector product (HVP)
and full Hessian from `gpr/derivatives/RadialMeanDerivatives.h`, by four
methods: analytic (hand-coded), generated (SymPy CSE), hyperdual and jet.
The protocol is given under "Protocol as run" and "Commands" below; the
`BENCH-SPEC.md` of the autodiff-v1 handoff that it was taken from was never
committed to this repository. Nothing under `gpr/` was changed;
this directory only measures. File names without a directory in this README
are in `bench/autodiff-v1/`.

The measurements were taken on pre-merge trees. The build, machine and
run provenance is `env.txt`.

## Results

- Failures: none. All 384 benchmarks (3 profiles x 4 methods x 2 kinds x
  4 n x 4 m) completed 10 repetitions in each of the 7 processes
  (`failures.csv` is empty).
- Hyperdual and jet: slower than analytic in every cell (all 96
  profile, kind, n, m cells), with every bootstrap CI outside the A/A
  band.
- Generated vs analytic: no different from analytic. Every estimate lies
  in 0.865-1.014 and no CI lies wholly outside the A/A band made
  symmetric under inversion, [0.8648, 1.1563]: 92 of the 96 CIs lie
  wholly inside it, and 4 (m32 HVP at n = 32 and 512, m = 3 and 9, lower
  bounds 0.848-0.859) straddle its lower edge.
- Timing ranking vs instruction ranking: no contradiction in any of the
  324 method pairs with instruction counts (54 cells x 6 pairs).
- Absolute times: do not quote the nanosecond values in `summary.csv` as
  machine speeds; the session shifted by about 10% between processes (see
  the A/A band). Ratios within a process are unaffected.

### A/A band

Seed 1 was run a second time, as a separate process after seed 6, the
last process of the session. Per benchmark, ratio = median(rerun) /
median(first run), over 384 benchmarks (`aa.csv`):

| median | 5th percentile | 95th percentile | geometric mean |
|---|---|---|---|
| 1.0967 | 1.0581 | 1.1563 | 1.1015 |

The raw one-sided band sits above 1 because the seed-1 rerun was 10.2%
slower (geometric mean) as a uniform step at the end of the session:
almost every benchmark moved by a similar factor, and seeds 2 to 6 have
geometric-mean times within 0.6-4.3% of seed 1. A step of this kind
multiplies the analytic and the other methods alike within one process,
so it cancels in the method ratios, which are formed within one process
under random interleaving. It does mean the absolute times are not
comparable across sessions or machines.

`ratios.csv` carries two verdicts:
- `verdict_vs_symmetric_aa_band` (the reading used above): the
  orientation of an A/A ratio is arbitrary, so the band is closed under
  inversion, [min(p5, 1/p95), max(p95, 1/p5)] = [0.8648, 1.1563].
  Generated/analytic is "not different" in all 96 cells; hyperdual and
  jet are "slower" in all 96.
- `verdict_vs_aa_band`: the literal rule against the raw band [1.0581,
  1.1563]. Because that band lies above 1, every ratio near 1 falls
  below it, and this column reads "faster" for generated/analytic in 95
  of 96 cells. That reading is an artefact of the session step and is
  not a finding.

## Protocol as run

- Pinning: core 2 (`taskset -c 2`); core 2 exists on this 8-CPU guest.
  The affinity was not read back from `Cpus_allowed` in
  `/proc/<pid>/status`; one `ps` sample at the start of seed 1 showed the
  process on CPU 2.
- Order: seeds 1 to 6 and then the seed-1 rerun, each a separate
  process, serially. Within each process the 384 benchmarks ran under
  Google Benchmark random interleaving; there was no ABBA ordering of
  seeds or methods across processes.
- CPU frequency: the governor and turbo could not be set or read in the
  KVM guest (no cpufreq, intel_pstate or boost interface); see
  `env.txt`.
- Instruction counts: `instructions.tsv` comes from callgrind on this
  meson release build (see "Commands"). It differs from the handoff
  `data/instr.tsv` in all 216 rows, with the same method ranking in all
  54 cells (details below). The handoff file is not in this repository.
- Generated vs analytic against instructions: generated has fewer
  instructions than analytic in all 54 instruction cells. In 4 of them
  the timing point estimate flips (generated/analytic 1.0045, 1.0061,
  1.0067 and 1.0143, that is 1.005-1.014), each with a CI that contains
  1 (`contradictions.csv`). Over all 96 timing cells, 9 estimates exceed
  1 (1.0001-1.0143), all with CIs containing 1.
- Secondary timings: `RFFModel::meanHessianVector`,
  `Pullback::meanHessianVector` and `tersoffForces` were not run; they
  need benchmark harnesses that the patch does not provide.

### Ratios to analytic at n = 128 and 512, m = 27 and 81

Median over seeds of the per-seed ratio of medians, with the bootstrap 95%
CI over seeds (10000 draws, rng seed 20261120).

| profile | kind | n | m | generated/analytic | hyperdual/analytic | jet/analytic |
|---|---|---|---|---|---|---|
| se | hvp | 128 | 27 | 0.976 [0.925, 1.023] | 87.7 [82.3, 91.1] | 627 [606, 661] |
| se | hvp | 128 | 81 | 1.010 [0.996, 1.024] | 276 [268, 283] | 761 [741, 780] |
| se | hvp | 512 | 27 | 0.986 [0.970, 1.008] | 83.0 [81.2, 88.4] | 588 [582, 605] |
| se | hvp | 512 | 81 | 0.993 [0.973, 1.023] | 266 [260, 279] | 742 [728, 764] |
| se | hessian | 128 | 27 | 0.984 [0.969, 0.990] | 404 [393, 440] | 3326 [3100, 3449] |
| se | hessian | 128 | 81 | 0.984 [0.948, 1.014] | 2394 [2283, 2515] | 6696 [6630, 6783] |
| se | hessian | 512 | 27 | 0.981 [0.957, 1.001] | 434 [399, 445] | 3323 [3202, 3392] |
| se | hessian | 512 | 81 | 1.007 [0.977, 1.039] | 2555 [2437, 2611] | 7059 [6964, 7132] |
| m32 | hvp | 128 | 27 | 0.942 [0.930, 0.959] | 97.8 [95.7, 99.9] | 626 [617, 638] |
| m32 | hvp | 128 | 81 | 0.975 [0.954, 0.983] | 284 [277, 293] | 736 [725, 756] |
| m32 | hvp | 512 | 27 | 0.935 [0.921, 0.955] | 92.5 [90.3, 96.4] | 588 [566, 611] |
| m32 | hvp | 512 | 81 | 0.968 [0.963, 0.978] | 273 [265, 292] | 736 [714, 753] |
| m32 | hessian | 128 | 27 | 0.988 [0.967, 1.034] | 502 [484, 526] | 3581 [3486, 3721] |
| m32 | hessian | 128 | 81 | 1.000 [0.979, 1.029] | 2649 [2571, 2726] | 7161 [7035, 7211] |
| m32 | hessian | 512 | 27 | 0.969 [0.922, 0.982] | 491 [483, 512] | 3421 [3392, 3616] |
| m32 | hessian | 512 | 81 | 0.974 [0.936, 1.016] | 2689 [2489, 2827] | 7208 [6817, 7501] |
| m52 | hvp | 128 | 27 | 0.971 [0.943, 0.986] | 107 [105, 110] | 638 [621, 668] |
| m52 | hvp | 128 | 81 | 0.980 [0.970, 1.004] | 296 [290, 310] | 754 [737, 774] |
| m52 | hvp | 512 | 27 | 0.953 [0.946, 0.972] | 104 [102, 111] | 607 [585, 624] |
| m52 | hvp | 512 | 81 | 0.976 [0.959, 1.027] | 287 [281, 306] | 745 [738, 785] |
| m52 | hessian | 128 | 27 | 0.977 [0.927, 1.005] | 537 [511, 560] | 3550 [3414, 3701] |
| m52 | hessian | 128 | 81 | 1.000 [0.975, 1.011] | 2720 [2631, 2791] | 7144 [6996, 7237] |
| m52 | hessian | 512 | 27 | 0.985 [0.962, 1.004] | 552 [537, 559] | 3549 [3445, 3588] |
| m52 | hessian | 512 | 81 | 0.990 [0.960, 1.039] | 2778 [2704, 2869] | 7368 [7222, 7620] |

At n = 128, m = 27 the measured instruction ratios (`instructions.tsv`)
are hyperdual/analytic 45-63 (HVP) and 223-316 (Hessian), and
jet/analytic 491-537 and 2655-2919; the time ratios are larger than the
instruction ratios for both AD methods.

### Log-log slopes (`slopes.csv`)

Ranges over the three profiles and the four fixed values of the other
size:

| method | kind | slope in n | slope in m | slope in m at n = 512 |
|---|---|---|---|---|
| analytic | hvp | 0.96 to 1.06 | 0.46 to 0.60 | 0.56 to 0.60 |
| analytic | hessian | 0.91 to 0.98 | 0.85 to 0.96 | 0.85 to 0.86 |
| generated | hvp | 0.96 to 1.06 | 0.48 to 0.60 | 0.59 to 0.60 |
| generated | hessian | 0.91 to 0.98 | 0.86 to 0.95 | 0.86 to 0.87 |
| hyperdual | hvp | 0.97 to 1.01 | 1.54 to 1.84 | 1.56 to 1.84 |
| hyperdual | hessian | 0.98 to 1.01 | 2.47 to 2.77 | 2.49 to 2.77 |
| jet | hvp | 0.99 to 1.00 | 0.92 to 1.09 | 0.92 to 1.08 |
| jet | hessian | 0.99 to 1.00 | 1.87 to 2.04 | 1.87 to 2.04 |

Over m = 3 to 81 none of the methods reaches the asymptotic exponent in m
listed in the handoff `BENCH-SPEC.md` (1 and 2 for the closed forms, 2 and
3 for hyperdual), which is not in this repository.

### Deterministic cross-check

- `counts.tsv` (`--counts`) is byte-identical to the handoff
  `data/counts.tsv` (sha256
  4ae91088f82c6e7156e1e68170df93170240639d3b755d7829c1b86a46d45746).
  The handoff file is not in this repository; the hash is the record of
  the comparison, and `sha256sum bench/autodiff-v1/counts.tsv` returns
  it for the committed file. The `--counts` command under "Commands"
  regenerates the file.
- `instructions.tsv` differs from the handoff `data/instr.tsv` (not in
  this repository) in all 216 rows (same keys, same row order). Within
  every one of the 54 (profile, kind, n, m) cells the method ranking is
  the same. Ratios of this build to the handoff values, per method and
  kind:

  | method | hvp (min, median, max) | hessian (min, median, max) |
  |---|---|---|
  | analytic | 1.103, 1.147, 1.195 | 0.613, 0.913, 0.936 |
  | generated | 1.098, 1.146, 1.195 | 0.611, 0.910, 0.935 |
  | hyperdual | 0.396, 0.526, 0.688 | 0.394, 0.523, 0.683 |
  | jet | 0.962, 0.967, 0.978 | 0.942, 0.950, 0.963 |

  The handoff counted a standalone build of the driver; this one is the
  meson release build used for the timings.

## Commands

Run from the repository root. Toolchain, CPU and governor details are in
`env.txt`.

Build:

```
CC=gcc CXX=g++ FC=gfortran meson setup build-bench \
    -Dwith_tests=true -Duse_hdf5=false -Dbuildtype=release
ninja -C build-bench benchmarks/bench_radial_mean_derivatives
```

Timings, seeds 1-6 then the A/A rerun of seed 1, each a separate process,
serially, pinned to core 2:

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       GOTO_NUM_THREADS=1 BLIS_NUM_THREADS=1 FLEXIBLAS_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
       OMP_THREAD_LIMIT=1 OMP_DYNAMIC=FALSE
run() {
  GPRIDGE_BENCH_SEED=$1 taskset -c 2 \
    build-bench/benchmarks/bench_radial_mean_derivatives \
      --benchmark_repetitions=10 --benchmark_min_time=0.2s \
      --benchmark_enable_random_interleaving=true \
      --benchmark_format=json --benchmark_out=bench/autodiff-v1/raw/$2.json
}
for seed in 1 2 3 4 5 6; do run $seed radial-seed$seed; done
run 1 radial-seed1-aa
```

The committed JSON files are the benchmark output with one change: the
`host_name` value in `context` is replaced by `machine-` and the first 16
hex digits of the sha256 of `/etc/machine-id`:

```
MID=$(sha256sum /etc/machine-id | cut -c1-16)
sed -i "s/\"host_name\": \"[^\"]*\",/\"host_name\": \"machine-$MID\",/" \
    bench/autodiff-v1/raw/*.json
```

Each scrubbed file is then stored compressed, and the uncompressed `.json`
files are not committed:

```
for f in bench/autodiff-v1/raw/*.json; do gzip -n -9 "$f"; done
```

`gzip -n` omits the name and time stamp, so the `.gz` bytes are
reproducible from the JSON. sha256 of each uncompressed JSON (the
scrubbed content) and of each `.gz`:

| file | sha256 of .json | sha256 of .json.gz |
|---|---|---|
| `radial-seed1-aa.json` | `dac40deaf882b2cf595e625d0d88e2a8e8e756dd7e3a1eb61fef3d8595e2c196` | `2b11ea9433216a9e9d7517f1c9c511e27c03684c360e34e54f0d1568ae7677ff` |
| `radial-seed1.json` | `4f4e2bc6ba1152f0dc16291f9c321bc9e73a60ee5ee83035dd34334ba3c91ba7` | `3951b60effa341118b962f753ae7311ec129b7240e7cbc7e0dba8c2f24ae1688` |
| `radial-seed2.json` | `bff1e37e7578bc2bc2ef8344128370afe845d12f4802950950c52151386eeb1d` | `613a4bf54331083fdaedcdbffe3a170aeced864664559134820ed947c23dc949` |
| `radial-seed3.json` | `cf7df20ece8751f5c52caea7f09301b5617917935bc43152595f42e487d1f1c1` | `e1ff256497eab2fb49cc65a3ecb348f1a56085d32799ee8082932673e8a8d69e` |
| `radial-seed4.json` | `5cfda8edcad3d30321df77ab90548f6d87f23f276f1f326eff7959f5a591fbc3` | `cc06e203e915a70d5481ab45c6b765fff5bb8d2611f03a7b5ba969531fc9660f` |
| `radial-seed5.json` | `8367844fc1290894738d26c3d0a1732877014c6af9b0fa965dd3988b60bf6820` | `b33cbaf8474c1b278601fc9124ba6c9ddd368b0f119cf7097f9b37b7eebdcff5` |
| `radial-seed6.json` | `53350d876b0a23faffda954ef833ee48853bb71917eef52ea975ca3c52b65630` | `fe2295e5f952d5fb88364b5766dbd4affe8c02306be563d64fbf604fffe08f7c` |

`zcat bench/autodiff-v1/raw/radial-seed1.json.gz | sha256sum` checks a
file without unpacking it.

Deterministic cross-check (valgrind 3.22):

```
build-bench/benchmarks/bench_radial_mean_derivatives --counts \
    > bench/autodiff-v1/counts.tsv
python3 benchmarks/count_radial_mean_instructions.py \
    build-bench/benchmarks/bench_radial_mean_derivatives \
    > bench/autodiff-v1/instructions.tsv
```

Analysis (numpy); it locates its inputs relative to its own path and reads
the `.json.gz` files directly:

```
python3 bench/autodiff-v1/analyze.py
```

## Files

- `bench/autodiff-v1/raw/radial-seed{1..6}.json.gz`: main grid, one process per seed.
- `bench/autodiff-v1/raw/radial-seed1-aa.json.gz`: A/A rerun of seed 1 after seed 6.
- `env.txt`: lscpu, compiler, flags, pinning, thread variables, governor
  and turbo state.
- `counts.tsv`, `instructions.tsv`: deterministic cross-check.
- `analyze.py`: recomputes every CSV below from the raw JSON.
- `summary.csv`: per (profile, kind, n, m, method), median, quartiles and
  IQR of real time per evaluation over 6 seeds x 10 repetitions, with the
  instruction and operation counts where measured.
- `ratios.csv`: generated, hyperdual and jet over analytic, with bootstrap
  CI, both A/A verdicts and the instruction ratio.
- `slopes.csv`: log-log slopes in n at fixed m and in m at fixed n, with
  bootstrap CI.
- `aa.csv`: per-benchmark A/A ratios.
- `contradictions.csv`: every method pair ordered by instructions, with
  the timing ratio and CI; `contradicts` is "yes" when the timing CI lies
  wholly on the opposite side of 1.
- `failures.csv`: benchmarks that errored or are missing repetitions.
