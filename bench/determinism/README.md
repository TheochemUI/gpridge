# Run-to-run determinism on the UMA cells

Use these scripts for any claim that gprn does or does not repeat on the
44 UMA cells (`cells.txt`, the Baker and Birkholz sets of
`bench/terra/uma_baker_birkholz.json`). Do not build an argv by hand.

- `build_uma.sh SRC BUILD` builds `gprn` and `libuma_engine.so` in the
  pixi `scalapack` environment (torch 2.8 CPU, metatomic). That environment
  provides `cbindgen`; the host must also provide `gfortran` (or set
  `GPRIDGE_HOST_GFORTRAN` to it) before entering pixi.
- `run_uma_cells.py` replays each cell's archived GPRidge 0.5.0 band argv
  (`results/gpridge-0.5.0-<set>-r1/<set>/<cell>/band/gprn.argv.json` in
  Zenodo record 10.5281/zenodo.23776354) on the archived
  `data/uma/<set>_fr/<cell>.pt2` packages. It rewrites the output paths
  and applies `OVERRIDES`: `--converged-force 0.0514221
  --linalg-threads 1 --kernel-threads 1 --gp-observation-archive off
  --max-wall-seconds 600 --irc-certificate true`. The 600-second search
  budget includes the IRC certificate phase. Pass `--max-wall-seconds S`
  to the runner to replace that cap. Cells run one at a time, pinned to one
  core, with every thread pool at one.
- `compare.py A.csv B.csv` exits 0 only when every cell has the same
  calls, IRC label, convergence flag, exit code and band and certificate
  bytes. Both CSVs must contain the full cell list exactly once. For a
  subset run, pass `--cells FILE` with the same subset to the runner and
  comparator. Matching failed outcomes establish repeatability only;
  acceptance still requires the force and index checks.
- `check_package.py PACKAGE.pt2 GEOMETRY.con` evaluates a package
  repeatedly on one geometry. Run it on any package you export yourself.
  A package exported with `OMP_NUM_THREADS` above 1 by an exporter
  without `subprojects/packagefiles/rgpot/aoti-deterministic-export.patch`
  gives a new output on every call, and no gprn argv repeats on it.

```
PATH=$HOME/.pixi/bin:$PATH bench/determinism/build_uma.sh . build-uma
for run in 1 2; do
  python3 bench/determinism/run_uma_cells.py --gprn build-uma/gprn \
    --out runs/r$run --csv runs/r$run.csv --label r$run --core $((run + 1)) \
    --zenodo /path/to/zenodo/extract --prefix .pixi/envs/scalapack
done
python3 bench/determinism/compare.py runs/r1.csv runs/r2.csv
```

Each replay requires a new output directory and CSV, and resolves paths
before changing into the cell directory. Existing results are preserved.

## Perturbed repeats

A change that moves only rounding cannot pass the byte-identical
comparison. It is gated statistically instead, on seeded perturbed
repeats of the same 44 cells.

- `endpoint_scales.py --out scales.json` (pixi environment, torch)
  records for each endpoint the largest Cartesian vibrational curvature
  of the package's Hessian, `lambda_max`, and the perturbation RMSD
  `f / lambda_max` with `f` the `--converged-force` override. A
  displacement of that RMSD keeps the harmonic gradient inside the band's
  force tolerance, so the displaced endpoint is still the archived
  minimum as far as the tolerance can tell. `scales.json` is the record
  for the archived packages.
- `perturb_uma_cells.py --scales scales.json --seed N` replays every cell
  as `run_uma_cells.py` does, from both endpoints displaced by a Gaussian
  field seeded by SHA-256 of the seed, cell and endpoint, stripped of
  rigid motion and scaled to that RMSD. gprn seeds its band from the
  displaced endpoints. One seed gives both arms the same inputs.
- `compare_perturbed.py --base A*.csv --candidate B*.csv` passes when
  the candidate's oracle calls over all cells and seeds are fewer, its
  search time is lower by more than the base's per-seed spread, every
  saddle both arms converge to has the same IRC end bond graphs and lies
  within the energy and RMSD window the force tolerance implies at the
  IRC saddle curvature, and no cell has fewer connected certificates.

```
for seed in 0 1 2 3 4 5; do
  for arm in base cand; do
    python3 bench/determinism/perturb_uma_cells.py --gprn build-$arm/gprn \
      --scales bench/determinism/scales.json --seed $seed \
      --out runs/$arm-s$seed --csv runs/$arm-s$seed.csv --label $arm \
      --core <free core> --zenodo /path/to/zenodo/extract \
      --prefix .pixi/envs/scalapack
  done
done
python3 bench/determinism/compare_perturbed.py \
  --base runs/base-s?.csv --candidate runs/cand-s?.csv
```
