# Systematic GPRD configuration search

`tune_gprd.py` searches the user-facing dimer/GP knobs with Optuna (TPE,
multivariate) against the Hermes fixtures through the in-process NWChem
oracle. The scoring is lexicographic, encoded as one scalar to minimize:

    score = 1e6 * n_failed_cells + total_oracle_calls + 1e-3 * total_seconds

so convergence is a hard gate, calls rank feasible configurations, and
wall time breaks ties, in that order.

## Search space

| Knob | Flag | Range |
|---|---|---|
| initial rotations | `--dimer-init-rotations` | 1..6 |
| adaptive depth | `--dimer-adaptive-depth` | on/off |
| miscalibration tolerance | `--dimer-miscalibration-tolerance` (journal key `honesty_scale`, old flag name kept as alias) | 50..800 (log), only when adaptive |
| tolerance divisor | `--dimer-tolerance-divisor` | 10..200 (log) |
| spike window | `--dimer-max-energy` | 3..40 eV (log) |
| admission gate | `--dimer-oracle-admission-gate` | on/off |
| lengthscale floor | `--gp-lengthscale-floor` | off or 0.1..0.8 |
| early-stop metric | `--dimer-es-dist-metric` | emd / max1dlog / rmsd |
| adaptive ES threshold | `--dimer-adaptive-es-threshold` | on/off |
| full refits | `--gp-full-refits` | on/off |
| theta-shift refit skip | `--theta-shift-skip-auto` | on/off |

Fixed, deliberately outside the space: the published log(2) amplitude
ceiling (`--gp-published-magn-ceiling true`, the root-cause fix; turning
it off is a known catastrophic direction), the classic walk mode, the l2
convergence norm and published force metric (measurement parity with the
reference), and the oracle settings.

## Cell set and pruning

The trial cell list (`tune_cells.txt` in the work dir, `spin/idx` lines)
puts hard/pathology cells FIRST: cells run in batches of `--jobs`, the
cumulative score is reported after each batch, and the median pruner
kills a trial that is already losing before it spends the easy cells. A
per-cell `--timeout` (default 1800 s) counts as a failed cell.

## Running on rg.terra

Workers share one journal-file storage, so scale by adding array tasks:

    sbatch --array=0-2 bench/optuna/tune_workers.sbatch

Smoke test first: `python3 bench/optuna/tune_gprd.py --smoke`.
Progress: `optuna trials --study-name gprd-tune-v1 --storage <journal>`
or read `~/gprwork/optuna/<study>/trial_*/trial.txt`.

Winners are validated the same way as any other configuration change:
paired cells against the incumbent, then the full 500 on Elja.
