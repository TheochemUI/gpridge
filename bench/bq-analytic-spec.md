# Spec for BenchBot: analytic Bayesian quadrature (derivative, symmetric, lattice)

Not run by the author. Rules: no timing or call benchmarks outside BenchBot.
This file and `bench/bq-analytic/bench_bq_analytic.py` are documentation and
workload definitions; no number in either was measured.

* Base: the BQ v1 head `b5a6e66b5`. The default path (calls that do not use the
  new `gpr_bq_*` symbols) is bit-identical to the base.
* Candidate: the series head named in the handoff report.
* Build: `-Dwith_tests=false -Duse_hdf5=false -Dbuildtype=release`, Python
  binding built against it, same compiler and BLAS for both. `OMP_NUM_THREADS=1`,
  one process per (arm, seed), pinned to one core, serial.
* Seeds: 0 to 5 at least (n >= 6), each seed a fresh process. Report the median
  across seeds of the per-process median, and the min and max across seeds.

## Arms (`python bench/bq-analytic/bench_bq_analytic.py ARM SEED`)

The entry points are new, so the base cannot run them; every arm is timed on
the candidate only, and the questions below compare arms with each other.

1. `derivative_values`: derivative-BQ entry point with value data only, SE
   kernel, 3-D Lebesgue box, n in {64, 128, 256}.
2. `derivative_slopes`: n values plus n directional slopes (2n rows), n in
   {32, 64, 128}. Question: cost of the 2n x 2n Gram against arm 1 at equal n
   and at equal row count (arm 2 at n against arm 1 at 2n).
3. `symmetric`: fully symmetric quadrature, 3-D, generators in {4, 8, 16}.
   Question: growth with the generator count J (the solve is J x J).
4. `lattice`: rank-1 lattice, 6-D, n in {1021, 4093, 16381}, fixed shape,
   random shift. Question: growth with n (the circulant solve is O(n log n)).
5. `mixture`: certified Matern mixture rule construction, nu alternating
   1.5 and 2.5, tolerance 1e-6 to 1e-9 by size index 0 to 3. Question:
   construction cost against node count.

## Gate before timing

For every arm and seed the JSON `finite` field must be true. The `mean` and
`variance` for a given (arm, size, seed) must be identical bit for bit across
the repeats and across a second process with the same seed (determinism of the
serial path); a mismatch voids the timing for that arm. The default path of
the base is covered by the repository's own tests and by `bench/determinism`
(unchanged by this series).

## Output

One JSON line per (arm, size, seed); BenchBot aggregates. Do not compare arms
across different n.
