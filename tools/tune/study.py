# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Global search-factor study on the rgpot UMA arm.

One parameter set for every cell. The objective is oracle calls to
converge at 0.0514221 eV/A, one thread, observation archive off, with a
600 s cap. A cell that does not converge is charged the cap on both the
call objective and the wall-time objective.

TPE is paired with Hyperband (ASHA brackets) and the fidelity is the
number of training cells. CMA-ES is a second single-objective study.
NSGA-II minimises calls and wall time together.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import optuna
from optuna.pruners import HyperbandPruner
from optuna.samplers import CmaEsSampler, NSGAIISampler, TPESampler

from cells import SPLIT_SEED, Cell, assign_splits, load_cells

CAP_S = 600.0
FORCE = 0.0514221
# GP-surrogate factors only. Trust radius, L-BFGS memory and dimer
# rotation stay at the rgmin and rgsaddle defaults and are not sampled.
NATURAL = {
    "resolution": 0.5,
    "kernel_support": 1.0,
    "refit_evidence_nats": 1.0,
    "unc_convergence": None,
}
# Search domain around the derivations. These bounds are not defaults.
SPACE = {
    "resolution": (0.125, 2.0, "log"),
    "kernel_support": (0.5, 2.0, "linear"),
    "refit_evidence_nats": (0.25, 4.0, "log"),
    "unc_convergence": (0.005, 0.5, "log"),
}
DERIVATION = {
    "resolution": 0.5,
    "kernel_support": 1.0,
    "refit_evidence_nats": 1.0,
    "barrier_spread": 0.0,
    "unc_convergence": 0.05,
    "rotation_resolution": 1.0,
}


def suggest(trial: optuna.Trial) -> dict[str, float]:
    values = {}
    for name, (low, high, scale) in SPACE.items():
        if scale == "log":
            values[name] = trial.suggest_float(name, low, high, log=True)
        else:
            values[name] = trial.suggest_float(name, low, high)
    return values


def write_factors(path: Path, values: dict[str, float]) -> None:
    lines = [f"{key}={values[key]}" for key in SPACE]
    path.write_text("\n".join(lines) + "\n")


def parse_log(text: str) -> tuple[bool, int | None]:
    converged = bool(re.search(r"^Converged: yes\b", text, re.M))
    match = re.search(r"^Oracle calls \(to convergence\): (\d+)\b", text, re.M)
    calls = int(match.group(1)) if match else None
    return converged, calls


def recorded_command(
    gprn: Path, cell: Cell, data: Path, factors: Path | None, work: Path
) -> list[str]:
    """Recorded baker24_irc_gp_oie argv, with this cell's geometry and package.

    Charge and spin come from the package (the terra table), not from a
    cell argv that records spin 1 for a doublet. Trust radius, L-BFGS
    memory and dimer rotation are absent, so rgmin and rgsaddle keep
    their defaults. Archive is off, the wall cap is 600 s, and the
    device is cpu.
    """
    if cell.board == "baker":
        geometry = data / "baker" / "endpoints-irc" / cell.label
        model = data / "uma" / "baker24_fr" / f"{cell.label}.pt2"
    else:
        geometry = data / "birkholz" / "endpoints" / cell.label
        model = data / "uma" / "birkholz_fr" / f"{cell.label}.pt2"
    command = [
        "timeout",
        "--signal=TERM",
        str(int(CAP_S) + 30),
        str(gprn),
        "--reactant",
        str(geometry / "reactant.con"),
        "--product",
        str(geometry / "product.con"),
        "--nebmode",
        "gp_oie",
        "--use-mmf",
        "false",
        "--nimages",
        "18",
        "--converged-force",
        f"{FORCE}",
        "--max-iterations",
        "1000",
        "--max-wall-seconds",
        f"{CAP_S}",
        "--climbing-image",
        "true",
        "--idpp",
        "true",
        "--sidpp",
        "true",
        "--sidpp-geodesic",
        "true",
        "--potential",
        "uma",
        "--model",
        str(model),
        "--task-name",
        "omol",
        "--device",
        "cpu",
        "--uma-charge",
        str(cell.charge),
        "--uma-spin",
        str(cell.spin),
        "--gp-model-profile",
        "gprd_zbl",
        "--gp-zbl-prior-mean",
        "true",
        "--gp-learn-noise",
        "false",
        "--seed-full-chain",
        "true",
        "--geometric-spring",
        "false",
        "--ls-prior",
        "true",
        "--hyperparameter-mode",
        "scg",
        "--gp-adaptive-prune",
        "true",
        "--gp-adaptive-prune-max",
        "0",
        "--neb-band-engine",
        "internal-lbfgs",
        "--linalg-threads",
        "1",
        "--gp-hssvd",
        "true",
        "--seed",
        "42",
        "--gp-observation-archive",
        "off",
        "--output",
        str(work / "gpr_neb_out.h5"),
        "--write-con",
        str(work / "neb.con"),
    ]
    if factors is not None:
        command.extend(["--search-factors", str(factors)])
    return command


def run_cell(
    gprn: Path,
    cell: Cell,
    data: Path,
    factors: Path | None,
    work: Path,
    library_path: str,
) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    log_path = work / "run.log"
    command = recorded_command(gprn, cell, data, factors, work)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if library_path:
        env["LD_LIBRARY_PATH"] = library_path + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    started = time.monotonic()
    completed = subprocess.run(
        command,
        cwd=work,
        env=env,
        stdout=log_path.open("w"),
        stderr=subprocess.STDOUT,
        check=False,
    )
    wall = time.monotonic() - started
    text = log_path.read_text(errors="replace")
    converged, calls = parse_log(text)
    failed = (not converged) or calls is None or completed.returncode not in (0,)
    # A clean unconverged exit still prints the call count. It is a
    # failure and is charged the cap, so an early stop is not cheaper
    # than using the budget.
    if failed or calls is None:
        scored_calls = CAP_S
        scored_wall = CAP_S
    else:
        scored_calls = float(calls)
        scored_wall = wall
    return {
        "label": cell.label,
        "board": cell.board,
        "split": cell.split,
        "charge": cell.charge,
        "spin": cell.spin,
        "converged": bool(converged and calls is not None and not failed),
        "calls": calls,
        "wall_s": wall,
        "scored_calls": scored_calls,
        "scored_wall_s": scored_wall,
        "returncode": completed.returncode,
    }


def stage_cells(cells: list[Cell], dest: Path) -> list[Cell]:
    """Birkholz ships both endpoints in one xyz. gprn reads one frame per file."""
    from ase.io import read, write

    staged: list[Cell] = []
    for cell in cells:
        if cell.board != "birkholz":
            staged.append(cell)
            continue
        folder = dest / cell.label
        folder.mkdir(parents=True, exist_ok=True)
        frames = read(cell.reactant, index=":")
        if len(frames) != 2:
            raise RuntimeError(f"{cell.label} initial.xyz has {len(frames)} frames")
        reactant = folder / "reactant.con"
        product = folder / "product.con"
        write(reactant, frames[0], format="eon")
        write(product, frames[1], format="eon")
        staged.append(
            Cell(
                label=cell.label,
                board=cell.board,
                charge=cell.charge,
                spin=cell.spin,
                box=cell.box,
                reactant=reactant,
                product=product,
                split=cell.split,
            )
        )
    return staged


def evaluate(
    gprn: Path,
    cells: list[Cell],
    data: Path,
    factors: Path | None,
    work: Path,
    jobs: int,
    library_path: str,
) -> list[dict]:
    def one(cell: Cell) -> dict:
        return run_cell(
            gprn,
            cell,
            data,
            factors,
            work / cell.label,
            library_path,
        )

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        return list(pool.map(one, cells))


def totals(rows: list[dict]) -> tuple[float, float]:
    return (
        sum(row["scored_calls"] for row in rows),
        sum(row["scored_wall_s"] for row in rows),
    )


def make_study(storage: str, name: str, sampler, pruner=None, directions=None):
    kwargs = {"study_name": name, "storage": storage, "load_if_exists": True, "sampler": sampler}
    if directions is None:
        kwargs["direction"] = "minimize"
    else:
        kwargs["directions"] = directions
    if pruner is not None:
        kwargs["pruner"] = pruner
    return optuna.create_study(**kwargs)


def objective_factory(gprn, train, data, root, library_path, kind: str):
    def objective(trial: optuna.Trial):
        values = suggest(trial)
        root.mkdir(parents=True, exist_ok=True)
        factors = root / f"trial-{trial.number}.factors"
        write_factors(factors, values)
        calls = 0.0
        wall = 0.0
        rows = []
        # Fidelity is a prefix of the fixed train order. Hyperband prunes
        # on the mean call score of the cells seen so far.
        for count, cell in enumerate(train, start=1):
            row = run_cell(
                gprn,
                cell,
                data,
                factors,
                root / f"trial-{trial.number}" / cell.label,
                library_path,
            )
            rows.append(row)
            calls += row["scored_calls"]
            wall += row["scored_wall_s"]
            if kind == "tpe":
                trial.report(calls / count, count)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        (root / f"trial-{trial.number}.json").write_text(json.dumps(rows, indent=2))
        if kind == "nsga":
            return calls, wall
        return calls

    return objective


def importance(study: optuna.Study) -> dict:
    try:
        return {
            str(key): float(value)
            for key, value in optuna.importance.get_param_importances(study).items()
        }
    except Exception as exc:  # noqa: BLE001 - a short study may not support fANOVA
        return {"error": str(exc)}


def observed_slices(study: optuna.Study) -> dict:
    slices = {}
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
    for name in SPACE:
        points = sorted(
            (t.params[name], t.value) for t in complete if name in t.params
        )
        slices[name] = [{"value": value, "calls": calls} for value, calls in points]
    return slices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gprn", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--storage", required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--oracle-path", default="engine")
    parser.add_argument("--library-path", default="")
    parser.add_argument("--tpe-trials", type=int, default=12)
    parser.add_argument("--cma-trials", type=int, default=8)
    parser.add_argument("--nsga-trials", type=int, default=8)
    parser.add_argument(
        "--phase",
        choices=("split", "baseline", "tpe", "cma", "nsga", "report"),
        required=True,
    )
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.INFO)
    cells = assign_splits(load_cells())
    train = [cell for cell in cells if cell.split == "train"]
    held = [cell for cell in cells if cell.split == "heldout"]
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "split.json").write_text(
        json.dumps(
            [
                {
                    "label": cell.label,
                    "board": cell.board,
                    "split": cell.split,
                    "charge": cell.charge,
                    "spin": cell.spin,
                    "box": cell.box,
                }
                for cell in cells
            ],
            indent=2,
        )
    )
    if args.phase == "split":
        print(f"train {len(train)} heldout {len(held)}")
        return
    if args.phase == "baseline":
        rows = evaluate(
            args.gprn,
            cells,
            args.data,
            None,
            args.work / "baseline",
            args.jobs,
            args.library_path,
        )
        (args.work / "baseline.json").write_text(json.dumps(rows, indent=2))
        calls, wall = totals(rows)
        print(f"baseline calls={calls} wall={wall}")
        return

    storage = args.storage
    if args.phase == "tpe":
        study = make_study(
            storage,
            "tpe-hyperband",
            TPESampler(seed=SPLIT_SEED, multivariate=True),
            HyperbandPruner(min_resource=2, max_resource=len(train), reduction_factor=3),
        )
        study.optimize(
            objective_factory(
                args.gprn, train, args.data, args.work / "tpe", args.library_path, "tpe"
            ),
            n_trials=args.tpe_trials,
        )
        return
    if args.phase == "cma":
        study = make_study(storage, "cmaes", CmaEsSampler(seed=SPLIT_SEED))
        study.optimize(
            objective_factory(
                args.gprn, train, args.data, args.work / "cma", args.library_path, "cma"
            ),
            n_trials=args.cma_trials,
        )
        return
    if args.phase == "nsga":
        study = make_study(
            storage,
            "nsga2",
            NSGAIISampler(seed=SPLIT_SEED),
            directions=["minimize", "minimize"],
        )
        study.optimize(
            objective_factory(
                args.gprn, train, args.data, args.work / "nsga", args.library_path, "nsga"
            ),
            n_trials=args.nsga_trials,
        )
        return

    report = {}
    for name in ("tpe-hyperband", "cmaes", "nsga2"):
        try:
            study = optuna.load_study(study_name=name, storage=storage)
        except KeyError:
            continue
        block = {"n_trials": len(study.trials)}
        if name != "nsga2":
            block["importance"] = importance(study)
            block["slices"] = observed_slices(study)
            if study.best_trial is not None:
                block["best_params"] = study.best_trial.params
                block["best_value"] = study.best_trial.value
        else:
            block["pareto"] = [
                {"params": trial.params, "values": trial.values}
                for trial in study.best_trials
            ]
        report[name] = block
    (args.work / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
