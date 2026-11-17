# /// script
# requires-python = ">=3.11"
# dependencies = ["optuna>=4.0"]
# ///
"""Search the dimer configuration space on a Hermes cell panel.

Objective is two-term and reported as a single scalar: every cell that
fails to converge costs more than any plausible saddle, so unconverged
cells are charged a fixed penalty and converged cells are charged their
oracle calls. Minimising the mean therefore prefers configurations that
converge cells first and spend fewer calls second.

``HERMES_BENCH_ROOT`` defaults to ``bench_data/hermes-uma`` in the repository;
``GPRD`` defaults to ``build-diag2/gprd``.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import statistics
import sys
import time
from pathlib import Path

import optuna

ROOT = Path(__file__).resolve().parents[3]
H = Path(os.environ.get("HERMES_BENCH_ROOT", ROOT / "bench_data" / "hermes-uma"))
DRIVER = os.environ.get("GPRD", str(ROOT / "build-diag2" / "gprd"))
FAIL_PENALTY = 400.0  # calls-equivalent charge for a non-converged cell
CALLS = re.compile(r"assemble observations n=(\d+)")


def run_cell(label, trial_dir, flags, timeout_s):
    w = os.path.join(trial_dir, label)
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(os.path.join(w, "torch-scratch"), exist_ok=True)
    env = dict(os.environ)
    env["TMPDIR"] = os.path.join(w, "torch-scratch")
    env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(w, "torch-scratch", "inductor")
    env["TRITON_CACHE_DIR"] = os.path.join(w, "torch-scratch", "triton")
    env["OMP_NUM_THREADS"] = "1"
    cmd = [
        DRIVER,
        "--pos",
        f"{H}/inputs/{label}/pos.con",
        "--orient",
        f"{H}/inputs/{label}/direction.dat",
        "--config",
        f"{H}/inputs/{label}/params.bin",
        "--potential",
        "uma",
        "--model",
        f"{H}/pkg_box/{label}.pt2",
        "--task-name",
        "omol",
        "--uma-charge",
        "0",
        "--uma-spin",
        "1",
        "--uncertainty-mode",
        "map",
        "--hyperparameter-mode",
        "scg",
        "--gp-hssvd",
        "true",
        "--gp-no-output-norm",
        "true",
    ] + flags
    t0 = time.time()
    try:
        pr = subprocess.run(
            cmd,
            cwd=w,
            env=env,
            timeout=timeout_s,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
        out, rc = pr.stdout, pr.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = (e.output or ""), 124
    wall = time.time() - t0
    if isinstance(out, bytes):
        out = out.decode("utf-8", "replace")
    open(os.path.join(w, "run.log"), "w").write(out)
    converged = rc == 0 and "Converged: yes" in out
    n = CALLS.findall(out)
    calls = int(n[-1]) if n else None
    return {
        "label": label,
        "converged": converged,
        "calls": calls,
        "wall": wall,
        "rc": rc,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True, help="comma-separated cell labels")
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--workdir", default=os.path.expanduser("~/optuna_runs"))
    ap.add_argument(
        "--storage", default="sqlite:///" + os.path.expanduser("~/hermes_study.db")
    )
    ap.add_argument("--study", default="hermes_dimer_config")
    a = ap.parse_args()
    panel = [x for x in a.panel.split(",") if x]
    os.makedirs(a.workdir, exist_ok=True)

    def objective(trial):
        flags = []
        # Priors. Both are off in the shipped campaign; ls-prior was never
        # even reachable from the dimer before it was wired.
        flags += [
            "--ls-prior",
            str(trial.suggest_categorical("ls_prior", [True, False])).lower(),
        ]
        zbl = trial.suggest_categorical("zbl_prior_mean", [True, False])
        if zbl:
            flags += ["--gp-zbl-prior-mean", "true"]
        profile = trial.suggest_categorical(
            "model_profile", ["none", "gprd_zbl", "chemgp"]
        )
        if profile != "none":
            flags += ["--gp-model-profile", profile]
        # Cost lever: cap the gradient-enhanced design instead of growing it.
        aset = trial.suggest_categorical("active_set", [0, 32, 64, 128])
        if aset:
            flags += ["--gp-hssvd-local-active-set-size", str(aset)]
        # Suspected timeout driver: LMDB writes on shared storage.
        archive = trial.suggest_categorical("archive", [True, False])
        if archive:
            flags += ["--gp-observation-archive", "auto"]

        td = os.path.join(a.workdir, f"trial_{trial.number:03d}")
        os.makedirs(td, exist_ok=True)
        scores, recs = [], []
        for i, label in enumerate(panel):
            r = run_cell(label, td, flags, a.timeout)
            recs.append(r)
            scores.append(
                float(r["calls"]) if (r["converged"] and r["calls"]) else FAIL_PENALTY
            )
            trial.report(statistics.mean(scores), i)
            if trial.should_prune():
                json.dump(recs, open(os.path.join(td, "cells.json"), "w"), indent=1)
                raise optuna.TrialPruned()
        json.dump(recs, open(os.path.join(td, "cells.json"), "w"), indent=1)
        trial.set_user_attr("converged", sum(1 for r in recs if r["converged"]))
        trial.set_user_attr("flags", " ".join(flags))
        trial.set_user_attr("cells", recs)
        return statistics.mean(scores)

    study = optuna.create_study(
        direction="minimize",
        study_name=a.study,
        storage=a.storage,
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=4),
    )
    study.optimize(objective, n_trials=a.trials)
    print("BEST value %.1f" % study.best_value)
    print("BEST params", json.dumps(study.best_params))
    print("BEST flags", study.best_trial.user_attrs.get("flags"))
    print(
        "BEST converged", study.best_trial.user_attrs.get("converged"), "of", len(panel)
    )


if __name__ == "__main__":
    sys.exit(main())
