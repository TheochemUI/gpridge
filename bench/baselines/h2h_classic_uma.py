#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Head-to-head of gprn, Sella, and the ASE dimer on classic UMA cells.

The dimer settings are the ones in ``uma_baker24_fsm_ric.py``: mlfsm
FreezingString with RIC interpolation, Cartesian L-BFGS-B (maxiter 2,
maxls 3, dmax 0.3 A, 18 minimum nodes), then an ASE dimer of order 1.
gprn uses the v0.5.0 Baker publication argv: ``gprd_zbl``, ``rgmin:lbfgs``,
the 18-image IDPP/SIDPP band, ``--seed-full-chain true``, an active set
of 128, ``--linalg-mode library``, and 4 ranks with 2 BLAS threads.
Sella and the ASE dimer then start from the highest-energy image of
that converged band (primary). The linear midpoint and the FSM peak
stay as a labelled secondary. The band's force calls are counted on
gpridge. Competitor rows count only their own PES calls.

Each seed has a wall cap. Large logs stay in ``--scratch``; this script
appends one CSV row per run.

Invoke under a clean environment, for example::

    env -i PATH=/usr/bin:/bin HOME=/opt/empty LANG=C LC_ALL=C \\
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        HUGGINGFACE_HUB_CACHE=/opt/hf-hub FAIRCHEM_CACHE_DIR=/opt/hf-hub HF_HUB_OFFLINE=1 \\
        /opt/uma-venv/bin/python bench/baselines/h2h_classic_uma.py \\
        --gprn /opt/gpridge-h2h-build/gprn --pt2-dir /opt/uma-pt2
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path


def _con_io():
    here = Path(__file__).resolve()
    for parent in here.parents:
        nested = parent / "scripts" / "con_io.py"
        if nested.is_file():
            folder = str(nested.parent)
            if folder not in sys.path:
                sys.path.insert(0, folder)
            break
    else:
        raise ImportError("scripts/con_io.py was not found")
    import importlib

    return importlib.import_module("con_io")


FMAX_DEFAULT = 0.0514221
WALL_DEFAULT = 600
NAMED_CELLS = (
    "12_ethane_h2_abstraction",
    "11_grignard",
    "16_oxirane",
)
CSV_FIELDS = (
    "cell",
    "method",
    "seed",
    "role",
    "success",
    "wall_s",
    "force_calls",
    "note",
    "start",
)
# The published Baker band. Birkholz's band in the same argv stops at 0.1 eV/A.
_BIRKHOLZ_BAND_FMAX = 0.1

_ELAPSED = re.compile(r"Elapsed time:\s*([0-9.]+)s")
_CALLS = re.compile(r"Oracle calls \(to convergence\):\s*(\d+)")
_CONVERGED = re.compile(r"Converged:\s*(yes|no)")


def parse_gprn_log(text: str) -> dict:
    """Pull convergence, wall, and oracle calls out of a gprn log."""
    converged = _CONVERGED.findall(text)
    elapsed = _ELAPSED.findall(text)
    calls = _CALLS.findall(text)
    return {
        "success": bool(converged) and converged[-1] == "yes",
        "wall_s": float(elapsed[-1]) if elapsed else None,
        "force_calls": int(calls[-1]) if calls else None,
    }


def child_env() -> dict:
    """Environment for a child process: the allowlist, nothing else."""
    keep = (
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "HUGGINGFACE_HUB_CACHE",
        "HF_HUB_OFFLINE",
        "HF_HOME",
        "FAIRCHEM_CACHE_DIR",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "TORCH_NUM_THREADS",
    )
    return {key: os.environ[key] for key in keep if key in os.environ}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_manifest(data_root: Path) -> dict:
    path = data_root / "baker" / "endpoints-uma" / "manifest.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text()).get("labels", {})


def _label_from_package(name: str) -> str:
    for prefix in ("baker-", "birkholz-"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def baker_endpoint_dir(data_root: Path, label: str) -> Path:
    """Publication Baker cells use the IRC endpoints. Fall back to the UMA set."""
    irc = data_root / "baker" / "endpoints-irc" / label
    if (irc / "reactant.con").is_file() and (irc / "product.con").is_file():
        return irc
    return data_root / "baker" / "endpoints-uma" / label


def discover_cells(
    data_root: Path, pt2_dir: Path, only: list[str] | None
) -> list[dict]:
    """Pair packaged models with the endpoint files the tree actually has."""
    manifest = _load_manifest(data_root)
    packaged = {path.stem: path for path in sorted(pt2_dir.glob("*.pt2"))}
    found: list[dict] = []
    if only:
        labels = list(only)
    else:
        labels = []
        for name in packaged:
            label = _label_from_package(name)
            if label not in labels:
                labels.append(label)
        labels = [label for label in NAMED_CELLS if label in labels] + [
            label for label in labels if label not in NAMED_CELLS
        ]
    for label in labels:
        matches = [
            path
            for name, path in packaged.items()
            if _label_from_package(name) == label
        ]
        if len(matches) != 1:
            continue
        baker = baker_endpoint_dir(data_root, label)
        birk = data_root / "birkholz" / label
        cell = {"label": label, "pt2": matches[0]}
        if (baker / "reactant.con").is_file() and (baker / "product.con").is_file():
            meta = manifest.get(label, {})
            cell.update(
                {
                    "kind": "baker",
                    "reactant": baker / "reactant.con",
                    "product": baker / "product.con",
                    "charge": int(meta.get("charge", 0)),
                    "mult": int(meta.get("spin", 1)),
                }
            )
            found.append(cell)
        elif (birk / "initial.xyz").is_file():
            cell.update(
                {
                    "kind": "birkholz",
                    "xyz": birk / "initial.xyz",
                    "charge": int((birk / "chg").read_text().strip()),
                    "mult": int((birk / "mult").read_text().strip()),
                }
            )
            found.append(cell)
    return found


def _endpoints(cell: dict, scratch: Path):
    """Return reactant and product Atoms, and .con paths gprn can read."""
    io = _con_io()
    if cell["kind"] == "baker":
        found = {
            path.name: io.atoms_from_frame(frame)
            for path, frame in io.select_endpoint_frames(cell["reactant"].parent)
        }
        return (
            found["reactant.con"],
            found["product.con"],
            cell["reactant"],
            cell["product"],
        )
    frames = io.read_structure(cell["xyz"], index=":")
    if len(frames) < 2:
        raise RuntimeError(f"{cell['label']}: initial.xyz needs two frames")
    reactant, product = frames[0], frames[1]
    dest = scratch / "endpoints"
    dest.mkdir(parents=True, exist_ok=True)
    for atoms in (reactant, product):
        atoms.set_cell([25.0, 25.0, 25.0])
        atoms.set_pbc(False)
    reactant_con = dest / "reactant.con"
    product_con = dest / "product.con"
    io.write_atoms(reactant_con, reactant)
    io.write_atoms(product_con, product)
    return reactant, product, reactant_con, product_con


def _stamp_charge(atoms, charge: int, mult: int) -> None:
    atoms.info.update({"charge": charge, "spin": mult})
    charges = atoms.get_initial_charges()
    charges[0] = charge
    moments = atoms.get_initial_magnetic_moments()
    moments[0] = mult - 1
    atoms.set_initial_charges(charges)
    atoms.set_initial_magnetic_moments(moments)


def _seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)


def _uma_calculator():
    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = pretrained_mlip.get_predict_unit("uma-s-1p1", device=device)
    return FAIRChemCalculator(predictor, task_name="omol")


def _counting(base):
    from ase.calculators.calculator import Calculator, all_changes

    class Counting(Calculator):
        implemented_properties = list(base.implemented_properties)

        def __init__(self):
            super().__init__()
            self.n_calls = 0

        def calculate(
            self, atoms=None, properties=("energy",), system_changes=all_changes
        ):
            super().calculate(atoms, properties, system_changes)
            self.n_calls += 1
            base.calculate(atoms, properties, system_changes)
            self.results = dict(base.results)

    return Counting()


def _fmax(atoms) -> float:
    import numpy as np

    forces = atoms.get_forces()
    return float(np.sqrt((forces**2).sum(axis=1)).max())


def gpridge_publication_args(
    cell, reactant_con, product_con, gprn: Path, seed: int, wall: int, fmax: float
) -> list[str]:
    """The v0.5.0 publication argv, with local paths.

    Baker matches ``results/gpridge-0.5.0-baker-r1/*/band/gprn.argv.json``.
    Birkholz matches the band argv: force tolerance 0.1 eV/A, freeze on,
    drift budget off. ``--gp-atomic-environments`` is not in either argv.
    """
    birkholz = cell["kind"] == "birkholz"
    args = [
        "mpirun",
        "--bind-to",
        "none",
        "-np",
        "4",
        str(gprn),
        "--reactant",
        str(reactant_con),
        "--product",
        str(product_con),
        "--nebmode",
        "gp_oie",
        "--use-mmf",
        "false",
        "--nimages",
        "18",
        "--converged-force",
        f"{_BIRKHOLZ_BAND_FMAX:.1f}" if birkholz else f"{fmax:.7f}",
        "--max-iterations",
        "200" if birkholz else "1000",
        "--max-wall-seconds",
        str(wall),
        "--climbing-image-converged-only",
        "true",
        "--climbing-image",
        "true",
        "--ci-index-certificate",
        "false",
        "--band-refinements",
        "0" if birkholz else "1",
        "--band-certificate-force-scale",
        "0.0",
        "--idpp",
        "true",
        "--sidpp",
        "true",
        "--sidpp-geodesic",
        "true",
        "--gp-manifold-chart",
        "false",
        "--gp-active-posterior",
        "true",
        "--gp-environment-residuals",
        "false",
        "--gp-prior-mean-statistic",
        "max",
        "--gp-pair-cutoff",
        "0.0",
        "--gp-pair-cutoff-width",
        "0.0",
        "--potential",
        "uma",
        "--model",
        str(cell["pt2"]),
        "--task-name",
        "omol",
        "--uma-charge",
        str(cell["charge"]),
        "--uma-spin",
        str(cell["mult"]),
        "--device",
        "cpu",
        "--gp-nonperiodic",
        "true",
        "--dimer-kappa-beta",
        "5.0",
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
        "--spring-constant",
        "5.0",
        "--ls-prior",
        "true",
        "--uncertainty-mode",
        "map",
        "--hyperparameter-mode",
        "rgmin:lbfgs",
        "--neb-band-engine",
        "rg-lbfgs",
        "--gp-adaptive-prune",
        "true",
        "--gp-adaptive-prune-max",
        "128",
        "--gp-hssvd",
        "false",
        "--linalg-threads",
        "2",
        "--seed",
        str(seed),
        "--gp-observation-archive",
        "auto",
        "--write-con",
        "band.con",
        "--gp-drift-budget",
        "false" if birkholz else "true",
        "--kernel-support-freezes-band",
        "true" if birkholz else "false",
        "--band-midpoint-certificate",
        "false",
        "--gp-report-level",
        "1",
        "--linalg-mode",
        "library",
        "--kernel-threads",
        "1",
    ]
    if not birkholz:
        args[
            args.index("--band-midpoint-certificate") : args.index(
                "--band-midpoint-certificate"
            )
        ] = [
            "--mmf-handoff-policy",
            "gp-band-fallback",
        ]
    if cell.get("environment_types"):
        args.extend(["--gp-environment-types", str(cell["environment_types"])])
    if birkholz:
        args.extend(
            [
                "--theta-shift-skip-auto",
                "true",
                "--gp-anneal-stage",
                "true",
                "--gp-anneal-budget",
                "0",
                "--gp-anneal-every",
                "0",
            ]
        )
    return args


def run_gpridge(
    cell,
    reactant_con,
    product_con,
    scratch: Path,
    gprn: Path,
    seed: int,
    wall: int,
    fmax: float,
) -> dict:
    work = scratch / "gpridge" / f"seed-{seed}"
    work.mkdir(parents=True, exist_ok=True)
    cmd = [
        "timeout",
        "--signal=TERM",
        str(wall),
        "stdbuf",
        "-oL",
        "-eL",
        *gpridge_publication_args(
            cell, reactant_con, product_con, gprn, seed, wall, fmax
        ),
    ]
    env = child_env()
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "1"
    t0 = time.monotonic()
    with (
        (work / "stdout.txt").open("w") as stdout,
        (work / "stderr.txt").open("w") as stderr,
    ):
        proc = subprocess.run(
            cmd,
            cwd=work,
            env=env,
            stdout=stdout,
            stderr=stderr,
            check=False,
        )
    timed = time.monotonic() - t0
    text = (work / "stdout.txt").read_text(errors="replace")
    parsed = parse_gprn_log(text)
    note = "converged" if parsed["success"] else "not_converged"
    if proc.returncode == 124 or proc.returncode < 0:
        note = "timeout"
        parsed["success"] = False
    elif proc.returncode not in (0, 2) and not parsed["success"]:
        note = "error"
    return {
        "success": int(parsed["success"]),
        "wall_s": parsed["wall_s"] if parsed["wall_s"] is not None else timed,
        "force_calls": parsed["force_calls"]
        if parsed["force_calls"] is not None
        else "",
        "note": note,
    }


def band_maximum(scratch: Path, seed: int):
    """Highest-energy image of a converged gpridge band. None otherwise."""
    work = scratch / "gpridge" / f"seed-{seed}"
    text = (
        (work / "stdout.txt").read_text(errors="replace")
        if (work / "stdout.txt").is_file()
        else ""
    )
    if not _CONVERGED.findall(text) or _CONVERGED.findall(text)[-1] != "yes":
        return None
    match = re.search(r"Max-energy image index:\s*(\d+)", text)
    band = work / "band.con"
    if match is None or not band.is_file():
        return None
    index = int(match.group(1))
    try:
        return _con_io().read_frame_atoms(band, index)
    except IndexError:
        return None


def run_sella(
    reactant,
    product,
    scratch: Path,
    seed: int,
    wall: int,
    fmax: float,
    charge: int,
    mult: int,
    guess=None,
    start: str = "linear_midpoint",
) -> dict:
    from sella import Sella

    reactant = reactant.copy()
    product = product.copy()
    _seed_everything(seed)
    work = scratch / "sella" / start / f"seed-{seed}"
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    deadline = t0 + wall
    base = _uma_calculator()
    calc = _counting(base)
    if guess is None:
        mid = reactant.copy()
        mid.positions = 0.5 * (reactant.positions + product.positions)
    else:
        mid = guess.copy()
    _stamp_charge(mid, charge, mult)
    mid.calc = calc
    opt = Sella(mid, order=1, logfile=str(work / "sella.log"), max_cpu_threads=1)
    success = False
    note = "not_converged"
    while time.monotonic() < deadline:
        opt.run(fmax=fmax, steps=1)
        if opt.converged():
            success = True
            note = "converged"
            break
    else:
        note = "timeout"
    if time.monotonic() >= deadline and not success:
        note = "timeout"
    return {
        "success": int(success),
        "wall_s": time.monotonic() - t0,
        "force_calls": calc.n_calls,
        "note": note,
    }


def _run_dimer_from_guess(
    guess,
    scratch: Path,
    seed: int,
    wall: int,
    fmax: float,
    charge: int,
    mult: int,
    start: str,
) -> dict:
    """ASE order-1 dimer from one geometry. No freezing-string search."""
    from ase.mep.dimer import DimerControl, MinModeAtoms, MinModeTranslate

    _seed_everything(seed)
    work = scratch / "dimer" / start / f"seed-{seed}"
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    deadline = t0 + wall
    base = _uma_calculator()
    calc = _counting(base)
    atoms = guess.copy()
    _stamp_charge(atoms, charge, mult)
    atoms.calc = calc
    control = DimerControl(
        initial_eigenmode_method="displacement",
        displacement_method="gauss",
        order=1,
        logfile=str(work / "dimer.log"),
    )
    mma = MinModeAtoms(atoms, control)
    mma.displace()
    opt = MinModeTranslate(mma, logfile=str(work / "dimer_opt.log"))
    success = False
    note = "not_converged"
    while time.monotonic() < deadline:
        opt.run(fmax=fmax, steps=1)
        if opt.converged():
            success = True
            note = "converged"
            break
    else:
        note = "timeout"
    if time.monotonic() >= deadline and not success:
        note = "timeout"
    return {
        "success": int(success),
        "wall_s": time.monotonic() - t0,
        "force_calls": calc.n_calls,
        "note": note,
    }


def run_dimer(
    reactant,
    product,
    scratch: Path,
    seed: int,
    wall: int,
    fmax: float,
    charge: int,
    mult: int,
    guess=None,
    start: str = "fsm_peak",
) -> dict:
    """FSM-RIC then ASE dimer, same settings as uma_baker24_fsm_ric.py."""
    from ase.mep.dimer import DimerControl, MinModeAtoms, MinModeTranslate
    from mlfsm.cos import FreezingString
    from mlfsm.opt import CartesianOptimizer

    reactant = reactant.copy()
    product = product.copy()
    _seed_everything(seed)
    work = scratch / "dimer" / start / f"seed-{seed}"
    work.mkdir(parents=True, exist_ok=True)
    for atoms in (reactant, product):
        _stamp_charge(atoms, charge, mult)
    if guess is not None:
        return _run_dimer_from_guess(
            guess, scratch, seed, wall, fmax, charge, mult, start
        )
    t0 = time.monotonic()
    deadline = t0 + wall
    base = _uma_calculator()
    fsm_calc = _counting(base)
    string = FreezingString(reactant, product, 18, "ric", 100, 0.0)
    optimizer = CartesianOptimizer(fsm_calc, "L-BFGS-B", 2, 3, 0.3)
    note = "not_converged"
    grew = True
    while string.growing:
        if time.monotonic() >= deadline:
            grew = False
            note = "timeout"
            break
        string.grow()
        string.optimize(optimizer)
    success = False
    calls = fsm_calc.n_calls
    if grew:
        nodes = list(string.r_string) + list(reversed(string.p_string))
        stored = list(string.r_energy) + list(reversed(string.p_energy))
        energies = []
        for img, energy in zip(nodes, stored):
            if energy is None:
                if time.monotonic() >= deadline:
                    note = "timeout"
                    break
                probe = img.copy()
                _stamp_charge(probe, charge, mult)
                probe.calc = fsm_calc
                energy = float(probe.get_potential_energy())
            energies.append(float(energy))
        if len(energies) == len(nodes) and energies:
            import numpy as np

            guess = nodes[int(np.argmax(energies))].copy()
            _stamp_charge(guess, charge, mult)
            ts_calc = _counting(base)
            guess.calc = ts_calc
            control = DimerControl(
                initial_eigenmode_method="displacement",
                displacement_method="gauss",
                order=1,
                logfile=str(work / "dimer.log"),
            )
            mma = MinModeAtoms(guess, control)
            mma.displace()
            opt = MinModeTranslate(mma, logfile=str(work / "dimer_opt.log"))
            while time.monotonic() < deadline:
                opt.run(fmax=fmax, steps=1)
                if opt.converged():
                    success = True
                    note = "converged"
                    break
            else:
                note = "timeout"
            calls = fsm_calc.n_calls + ts_calc.n_calls
            if time.monotonic() >= deadline and not success:
                note = "timeout"
    return {
        "success": int(success),
        "wall_s": time.monotonic() - t0,
        "force_calls": calls,
        "note": note,
    }


def _append_row(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.is_file()
    with csv_path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def _done(csv_path: Path) -> set[tuple]:
    if not csv_path.is_file():
        return set()
    with csv_path.open(newline="") as handle:
        return {
            (row["cell"], row["method"], row["seed"], row.get("start", ""))
            for row in csv.DictReader(handle)
        }


def report(csv_path: Path) -> str:
    with csv_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    lines = [
        "Band force calls are counted on gpridge. Sella and dimer rows count only their own PES calls.",
        "cell  method  start  success  median_wall_s  median_force_calls  n",
    ]
    cells = []
    for row in rows:
        if row["cell"] not in cells:
            cells.append(row["cell"])
    for cell in cells:
        for method in ("gpridge", "sella", "dimer"):
            starts = []
            for row in rows:
                if (
                    row["cell"] == cell
                    and row["method"] == method
                    and row.get("start", "") not in starts
                ):
                    starts.append(row.get("start", ""))
            for start in starts:
                group = [
                    row
                    for row in rows
                    if row["cell"] == cell
                    and row["method"] == method
                    and row.get("start", "") == start
                ]
                walls = [float(row["wall_s"]) for row in group if row["wall_s"] != ""]
                calls = [
                    float(row["force_calls"])
                    for row in group
                    if row["force_calls"] != ""
                ]
                success = sum(int(row["success"]) for row in group)
                wall = f"{statistics.median(walls):.3f}" if walls else ""
                call = f"{statistics.median(calls):.1f}" if calls else ""
                lines.append(
                    f"{cell}  {method}  {start}  {success}/{len(group)}  {wall}  {call}  {len(group)}"
                )
    return "\n".join(lines) + "\n"


def _run_job(
    cell,
    reactant,
    product,
    reactant_con,
    product_con,
    scratch,
    args,
    seed,
    method,
    role,
    start,
    guess,
    csv_path,
    done,
) -> None:
    key = (cell["label"], method, str(seed), start)
    if key in done:
        return
    print(f"start {cell['label']} {method} {role} {start} seed {seed}", flush=True)
    t0 = time.monotonic()
    try:
        if method == "gpridge":
            result = run_gpridge(
                cell,
                reactant_con,
                product_con,
                scratch,
                Path(args.gprn),
                seed,
                args.wall,
                args.fmax,
            )
        elif method == "sella":
            result = run_sella(
                reactant,
                product,
                scratch,
                seed,
                args.wall,
                args.fmax,
                cell["charge"],
                cell["mult"],
                guess,
                start,
            )
        elif method == "dimer":
            result = run_dimer(
                reactant,
                product,
                scratch,
                seed,
                args.wall,
                args.fmax,
                cell["charge"],
                cell["mult"],
                guess,
                start,
            )
        else:
            print(f"unknown method {method}", file=sys.stderr)
            raise SystemExit(1)
    except Exception as exc:
        print(
            f"fail {cell['label']} {method} seed {seed} {type(exc).__name__}",
            flush=True,
        )
        result = {
            "success": 0,
            "wall_s": time.monotonic() - t0,
            "force_calls": "",
            "note": type(exc).__name__,
        }
    row = {
        "cell": cell["label"],
        "method": method,
        "seed": seed,
        "role": role,
        "success": result["success"],
        "wall_s": f"{float(result['wall_s']):.3f}",
        "force_calls": result["force_calls"],
        "note": result["note"],
        "start": start,
    }
    _append_row(csv_path, row)
    done.add(key)
    print(
        f"done {cell['label']} {method} {start} seed {seed} "
        f"success={row['success']} wall={row['wall_s']} calls={row['force_calls']} {row['note']}",
        flush=True,
    )


def run(args: argparse.Namespace) -> int:
    data_root = Path(args.data_root)
    cells = discover_cells(data_root, Path(args.pt2_dir), args.cells)
    if not cells:
        print("no cells paired with a packaged model", file=sys.stderr)
        return 1
    csv_path = Path(args.csv)
    done = _done(csv_path)
    seeds = [int(piece) for piece in args.seeds.split(",")]
    methods = [piece.strip() for piece in args.methods.split(",")]
    for cell in cells:
        scratch = Path(args.scratch) / cell["label"]
        scratch.mkdir(parents=True, exist_ok=True)
        try:
            reactant, product, reactant_con, product_con = _endpoints(cell, scratch)
        except Exception as exc:
            print(f"{cell['label']} endpoints: {type(exc).__name__}", file=sys.stderr)
            continue
        for seed in seeds:
            jobs = []
            if "gpridge" in methods:
                jobs.append(("gpridge", "band", "endpoints", None))
            # Primary uses this seed's converged band. Secondary keeps the old starts.
            # Built after gpridge so a band written in this seed is visible.
            pending_competitors = [
                method for method in methods if method in ("sella", "dimer")
            ]
            for method, role, start, guess in jobs:
                _run_job(
                    cell,
                    reactant,
                    product,
                    reactant_con,
                    product_con,
                    scratch,
                    args,
                    seed,
                    method,
                    role,
                    start,
                    guess,
                    csv_path,
                    done,
                )
            if not pending_competitors:
                continue
            guess = band_maximum(scratch, seed)
            for method in pending_competitors:
                if guess is not None:
                    _run_job(
                        cell,
                        reactant,
                        product,
                        reactant_con,
                        product_con,
                        scratch,
                        args,
                        seed,
                        method,
                        "primary",
                        "band_maximum",
                        guess,
                        csv_path,
                        done,
                    )
                secondary = "linear_midpoint" if method == "sella" else "fsm_peak"
                _run_job(
                    cell,
                    reactant,
                    product,
                    reactant_con,
                    product_con,
                    scratch,
                    args,
                    seed,
                    method,
                    "secondary",
                    secondary,
                    None,
                    csv_path,
                    done,
                )
    if csv_path.is_file():
        print(report(csv_path), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=str(_repo_root() / "bench_data"))
    parser.add_argument("--pt2-dir", required=True)
    parser.add_argument("--gprn", required=True)
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument(
        "--cells", default=",".join(NAMED_CELLS), help="Comma labels, or 'all'."
    )
    parser.add_argument("--seeds", default="0,1,2,3,4,5")
    parser.add_argument("--methods", default="gpridge,sella,dimer")
    parser.add_argument("--wall", type=int, default=WALL_DEFAULT)
    parser.add_argument("--fmax", type=float, default=FMAX_DEFAULT)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.cells == "all":
        args.cells = None
    else:
        args.cells = [piece.strip() for piece in args.cells.split(",") if piece.strip()]
    if args.report_only:
        print(report(Path(args.csv)), end="")
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
