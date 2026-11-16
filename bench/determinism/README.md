# Run-to-run determinism on the UMA cells

Use these scripts for any claim that gprn does or does not repeat on the
44 UMA cells (`cells.txt`, the Baker and Birkholz sets of
`bench/terra/uma_baker_birkholz.json`). Do not build an argv by hand.

- `build_uma.sh SRC BUILD` builds `gprn` and `libuma_engine.so` in the
  pixi `scalapack` environment (torch 2.8 CPU, metatomic).
- `run_uma_cells.py` replays each cell's archived GPRidge 0.5.0 band argv
  (`results/gpridge-0.5.0-<set>-r1/<set>/<cell>/band/gprn.argv.json` in
  Zenodo record 10.5281/zenodo.23776354) on the archived
  `data/uma/<set>_fr/<cell>.pt2` packages. It rewrites the output paths
  and applies `OVERRIDES`: `--converged-force 0.0514221
  --linalg-threads 1 --kernel-threads 1 --gp-observation-archive off
  --max-wall-seconds 1200 --irc-certificate true`. Cells run one at a
  time, pinned to one core, with every thread pool at one.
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
