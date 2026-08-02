#!/usr/bin/env python3
"""Systematic GPRD configuration search with Optuna.

Scoring is lexicographic, encoded as a single scalar to minimize:

    score = 1e6 * n_failed + total_calls + 1e-3 * total_seconds

Convergence is the hard gate (one failed cell dominates any call count),
oracle calls rank feasible trials, and wall time breaks call ties. Cells
run in a fixed order (hard cells first) in batches; the cumulative score
is reported after each batch so the pruner can kill a trial that is
already worse than the median before it spends the easy cells.

Multi-worker safe: point every worker at the same --storage journal file.

Usage (single worker, 8 cells in flight):
    tune_gprd.py --trials 40 --jobs 8
Smoke test (one trial, first batch only):
    tune_gprd.py --smoke
"""

import argparse
import concurrent.futures as cf
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

HOME = Path.home()
DEF_ROOT = HOME / "Git/Github/TheochemUI/gpr_optim"
DEF_FIX = HOME / "Git/Github/TheochemUI/hermes_full_fixtures"
DEF_WORK = HOME / "gprwork/optuna"

FAIL_PENALTY = 1e6
TIME_WEIGHT = 1e-3

# Fixed base configuration: the oracle, the published measurement parity
# and the root-cause objective fix are not search dimensions. Everything
# the study searches is passed explicitly per trial and overrides the
# binary's defaults.
BASE_FLAGS = [
    "--potential", "nwchem", "--nwchem-basis", "3-21G",
    "--nwchem-theory", "scf", "--nwchem-scf-thresh", "1e-8",
    "--nwchem-charge", "0", "--nwchem-maxiter", "200",
    "--uncertainty-mode", "map", "--hyperparameter-mode", "scg",
    "--gp-model-profile", "gprd_zbl", "--gp-zbl-prior-mean", "false",
    "--gp-published-magn-ceiling", "true",
    "--dimer-walk-mode", "classic",
    "--convergence-force-norm", "l2",
    "--dimer-published-force-metric", "true",
]


def suggest_flags(trial):
    """Search space over the user-facing algorithmic knobs."""
    f = []
    f += ["--dimer-init-rotations",
          str(trial.suggest_int("init_rotations", 1, 6))]
    adaptive = trial.suggest_categorical("adaptive_depth", [True, False])
    f += ["--dimer-adaptive-depth", str(adaptive).lower()]
    if adaptive:
        f += ["--dimer-honesty-scale",
              f"{trial.suggest_float('honesty_scale', 50.0, 800.0, log=True):.6g}"]
    f += ["--dimer-tolerance-divisor",
          f"{trial.suggest_float('tolerance_divisor', 10.0, 200.0, log=True):.6g}"]
    f += ["--dimer-max-energy",
          f"{trial.suggest_float('max_energy', 3.0, 40.0, log=True):.6g}"]
    f += ["--dimer-oracle-admission-gate",
          str(trial.suggest_categorical("admission_gate", [True, False])).lower()]
    if trial.suggest_categorical("lengthscale_floor_on", [True, False]):
        f += ["--gp-lengthscale-floor",
              f"{trial.suggest_float('lengthscale_floor', 0.1, 0.8):.6g}"]
    else:
        f += ["--gp-lengthscale-floor", "-1"]
    f += ["--dimer-es-dist-metric",
          trial.suggest_categorical("es_dist_metric",
                                    ["emd", "max1dlog", "rmsd"])]
    f += ["--dimer-adaptive-es-threshold",
          str(trial.suggest_categorical("adaptive_es_threshold",
                                        [True, False])).lower()]
    f += ["--gp-full-refits",
          str(trial.suggest_categorical("full_refits", [True, False])).lower()]
    f += ["--theta-shift-skip-auto",
          str(trial.suggest_categorical("theta_shift_skip", [True, False])).lower()]
    return f


def run_cell(bin_path, fixtures, workdir, cell, flags, timeout_s, env,
             wrap=None):
    spin, idx = cell.split("/")
    mult, scf = ("2", "uhf") if spin == "doublet" else ("1", "rhf")
    cdir = workdir / f"{spin}_{idx}"
    wdir = cdir / "work"
    wdir.mkdir(parents=True, exist_ok=True)
    log = cdir / "run.log"
    fix = fixtures / spin / idx
    cmd = (list(wrap) if wrap else []) + [str(bin_path),
           "--pos", str(fix / "pos.con"),
           "--orient", str(fix / "direction.dat"),
           "--config", str(fix / "params.bin"),
           "--nwchem-multiplicity", mult, "--nwchem-scf-type", scf,
           ] + BASE_FLAGS + flags
    t0 = time.time()
    try:
        with open(log, "w") as lf:
            subprocess.run(cmd, cwd=wdir, stdout=lf, stderr=subprocess.STDOUT,
                           timeout=timeout_s, env=env)
    except subprocess.TimeoutExpired:
        pass
    wall = time.time() - t0
    text = log.read_text(errors="replace")
    conv = "Final convergence obtained" in text
    evals = None
    for m in re.finditer(r"image evaluations:\s*(\d+)", text):
        evals = int(m.group(1))
    shutil.rmtree(wdir, ignore_errors=True)
    log.unlink(missing_ok=True)
    return cell, conv, (evals if evals is not None else 0), wall


def make_objective(args, cells, env):
    def objective(trial):
        flags = suggest_flags(trial)
        tdir = Path(args.workdir) / args.study / f"trial_{trial.number:04d}"
        tdir.mkdir(parents=True, exist_ok=True)
        n_fail = 0
        calls = 0
        secs = 0.0
        step = 0
        results = []
        batches = [cells[i:i + args.jobs]
                   for i in range(0, len(cells), args.jobs)]
        if args.smoke:
            batches = batches[:1]
        for batch in batches:
            with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
                futs = [ex.submit(run_cell, args.bin, Path(args.fixtures),
                                  tdir, c, flags, args.timeout, env,
                                  args.wrap_argv)
                        for c in batch]
                for fut in cf.as_completed(futs):
                    cell, conv, evals, wall = fut.result()
                    results.append((cell, conv, evals, wall))
                    if not conv:
                        n_fail += 1
                    # A failed cell still spent its calls; count them so
                    # equally-failing trials rank by cost.
                    calls += evals
                    secs += wall
            step += 1
            score = FAIL_PENALTY * n_fail + calls + TIME_WEIGHT * secs
            trial.report(score, step)
            # Dominance prune only: fails never decrease, so a trial whose
            # fail count already exceeds the best completed trial's TOTAL
            # can no longer win the gate. Anything less certain runs the
            # full set; a median cut at the hard batch was measured killing
            # 7-fail candidates against an 8-fail incumbent over call noise.
            best_fails = _best_completed_fails(trial.study)
            if best_fails is not None and n_fail > best_fails:
                _log_trial(tdir, flags, results, score, pruned=True)
                raise optuna.TrialPruned()
        score = FAIL_PENALTY * n_fail + calls + TIME_WEIGHT * secs
        trial.set_user_attr("n_fail", n_fail)
        trial.set_user_attr("calls", calls)
        trial.set_user_attr("secs", round(secs, 1))
        _log_trial(tdir, flags, results, score, pruned=False)
        return score
    return objective


def _best_completed_fails(study):
    vals = [t.value for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE]
    if not vals:
        return None
    return int(min(vals) // FAIL_PENALTY)


def _log_trial(tdir, flags, results, score, pruned):
    with open(tdir / "trial.txt", "w") as f:
        f.write(" ".join(flags) + "\n")
        for cell, conv, evals, wall in results:
            f.write(f"{cell} conv={int(conv)} evals={evals} "
                    f"secs={wall:.0f}\n")
        f.write(f"score={score:.3f} pruned={int(pruned)}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(DEF_ROOT))
    p.add_argument("--bin", default=None)
    p.add_argument("--fixtures", default=str(DEF_FIX))
    p.add_argument("--cells", default=None,
                   help="file of spin/idx lines, hard cells first")
    p.add_argument("--workdir", default=str(DEF_WORK))
    p.add_argument("--study", default="gprd-tune-v1")
    p.add_argument("--storage", default=None)
    p.add_argument("--trials", type=int, default=40)
    p.add_argument("--jobs", type=int, default=8,
                   help="cells in flight inside one trial")
    p.add_argument("--timeout", type=float, default=1800.0,
                   help="per-cell wall cap; a timeout is a failed cell")
    p.add_argument("--seed", type=int, default=None,
                   help="sampler seed; leave unset for parallel workers")
    p.add_argument("--smoke", action="store_true",
                   help="one trial, first batch only")
    p.add_argument("--wrap", default=None,
                   help="launcher prefix for each cell, e.g. "
                        "'singularity exec --bind ... image.sif'; also "
                        "skips the terra-local library environment")
    args = p.parse_args()

    root = Path(args.root)
    args.bin = Path(args.bin or root / "build-terra-nwchem-rel/gprd")
    args.wrap_argv = shlex.split(args.wrap) if args.wrap else None
    cells_file = Path(args.cells or
                      Path(args.workdir) / "tune_cells.txt")
    cells = [ln.strip() for ln in cells_file.read_text().splitlines()
             if ln.strip() and not ln.startswith("#")]
    storage_path = Path(args.storage or
                        Path(args.workdir) / f"{args.study}.journal")
    storage_path.parent.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.update({
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "HDF5_USE_FILE_LOCKING": "FALSE",
    })
    if not args.wrap_argv:
        env_dir = root / ".pixi/envs/scalapack"
        nwchemc = (HOME / "Git/Github/OmniPotentRPC/nwchemc/"
                   "build-nwchem-system/libnwchemc.so")
        env.update({
            "NWCHEMC_LIBRARY": str(nwchemc),
            "RGPOT_NWCHEMC_ENGINE": str(nwchemc),
            "LD_LIBRARY_PATH": f"{env_dir}/lib:{nwchemc.parent}:"
                               + env.get("LD_LIBRARY_PATH", ""),
            "PATH": f"{env_dir}/bin:" + env["PATH"],
        })

    storage = JournalStorage(JournalFileBackend(str(storage_path)))
    study = optuna.create_study(
        study_name=args.study, storage=storage, direction="minimize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(
            seed=args.seed, multivariate=True, group=True),
        pruner=optuna.pruners.NopPruner(),
    )
    n = 1 if args.smoke else args.trials
    study.optimize(make_objective(args, cells, env), n_trials=n)
    done = [t for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE]
    if done:
        best = study.best_trial
        print(f"best trial {best.number}: score={best.value:.2f} "
              f"n_fail={best.user_attrs.get('n_fail')} "
              f"calls={best.user_attrs.get('calls')} "
              f"secs={best.user_attrs.get('secs')}")
        for k, v in sorted(best.params.items()):
            print(f"  {k} = {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
