# bench_distance: EESSI vs. default pixi

Host: Arch laptop, Intel Haswell. Load average non-trivial during the run
(σ is wide on several configs as a consequence).

Build flags (both): `--buildtype=release -Duse_openblas=true -Duse_hdf5=true
-Duse_highway=true -Duse_openmp=true -Dwith_tests=true`. google-benchmark
5 repetitions, 0.5s min time per config.

| benchmark | pixi mean ± σ [us] | EESSI mean ± σ [us] | delta | classification |
|-----------|-------------------:|---------------------:|------:|:---------------|
| `BM_dist_at/5/2/0` | 35 ± 1 | 30 ± 5 | +14.5% | noise |
| `BM_dist_at/10/2/0` | 36 ± 2 | 35 ± 4 | +3.1% | noise |
| `BM_dist_at/20/2/0` | 30 ± 10 | 37 ± 4 | -23.8% | noise |
| `BM_dist_at/40/2/0` | 42 ± 5 | 37 ± 6 | +11.4% | noise |
| `BM_dist_at/5/2/10` | 681 ± 105 | 698 ± 55 | -2.5% | noise |
| `BM_dist_at/10/2/10` | 708 ± 73 | 753 ± 29 | -6.3% | noise |
| `BM_dist_at/20/2/10` | 704 ± 40 | 679 ± 75 | +3.5% | noise |
| `BM_dist_at/40/2/10` | 691 ± 148 | 696 ± 27 | -0.7% | noise |
| `BM_dist_at/10/2/50` | 3592 ± 690 | 2646 ± 470 | +26.3% | EESSI faster |
| `BM_dist_at/20/2/50` | 5969 ± 1160 | 5428 ± 969 | +9.1% | noise |
| `BM_dist_at/40/2/50` | 6083 ± 670 | 9847 ± 3639 | -61.9% | pixi faster |
| `BM_dist_at/10/2/200` | 27887 ± 8176 | 12420 ± 1702 | +55.5% | EESSI faster |
| `BM_dist_at/20/2/200` | 14904 ± 1473 | 16255 ± 4868 | -9.1% | noise |
