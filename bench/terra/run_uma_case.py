#!/usr/bin/env python3
"""Run and validate one Baker band or Birkholz band-to-dimer case."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def execute(argv, directory, name, timeout):
    argv = [str(value) for value in argv]
    dump_json(directory / f"{name}.argv.json", argv)
    start = time.monotonic()
    with (directory / f"{name}.log").open("w") as log:
        try:
            proc = subprocess.run(
                argv,
                cwd=directory,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = 124
    return {"returncode": code, "wall_s": time.monotonic() - start}


def h5_values(path, dataset):
    proc = subprocess.run(
        ["h5dump", "-d", dataset, "-m", "%.17g", "-y", "-w", "0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    match = re.search(r"DATA \{(.*?)\}", proc.stdout, re.S)
    if not match:
        raise ValueError(f"missing data in {dataset}")
    return np.array([float(x) for x in match[1].split(",") if x.strip()])


def write_positions(template, positions, destination):
    """Preserve CON species order and fixed-atom flags for orientation rows."""
    lines = template.read_text().splitlines()
    result, atom, index = [], 0, 0
    while index < len(lines):
        line = lines[index]
        result.append(line)
        index += 1
        if not line.startswith("Coordinates of Component"):
            continue
        while index < len(lines) and re.match(r"^\s*-?\d", lines[index]):
            tail = " ".join(lines[index].split()[3:])
            xyz = " ".join(f"{value:.17g}" for value in positions[atom])
            result.append(f"{xyz} {tail}")
            atom += 1
            index += 1
    if atom != len(positions):
        raise ValueError(
            f"CON template has {atom} atoms, geometry has {len(positions)}"
        )
    destination.write_text("\n".join(result) + "\n")


def band_peak(band, template, destination):
    text = (band / "gprn.log").read_text()
    hits = re.findall(r"Max-energy image index:\s*(\d+)", text)
    if not hits or int(hits[-1]) == 0:
        raise ValueError("band does not report an interior maximum")
    peak = int(hits[-1])
    position = h5_values(band / "band.h5", f"/converged/{peak}/positions")
    left = h5_values(band / "band.h5", f"/converged/{peak - 1}/positions")
    right = h5_values(band / "band.h5", f"/converged/{peak + 1}/positions")
    tangent = right - left
    norm = np.linalg.norm(tangent)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("band peak has no finite tangent")
    write_positions(template, position.reshape(-1, 3), destination / "pos.con")
    np.savetxt(
        destination / "direction.dat", (tangent / norm).reshape(-1, 3), fmt="%.17g"
    )
    return peak


def oracle_calls(text):
    hits = re.findall(r"Oracle calls:\s*(\d+)", text)
    if hits:
        return int(hits[-1])
    hits = re.findall(
        r"total number of image evaluations:\s*(\d+)|\((\d+) image evaluations\)", text
    )
    return int(next(value for value in hits[-1] if value)) if hits else None


def run_case(args, config, spec, cell, record):
    from prepare_petmad_assets import write_capnp_params
    from rgpot_uma_calculator import UmaEngineCalculator

    model = args.data / spec["model"]
    if digest(model) != spec["sha256"]:
        raise ValueError("model checksum differs from the campaign manifest")
    endpoint = args.data / spec["endpoints"]
    reactant, product = endpoint / "reactant.con", endpoint / "product.con"
    record["inputs"] = {str(path): digest(path) for path in (model, reactant, product)}
    record["binaries"] = {name: digest(args.build / name) for name in ("gprn", "gprd")}
    dump_json(cell / "result.json", record)
    common = [
        "--potential",
        "uma",
        "--model",
        model,
        "--task-name",
        spec["task"],
        "--uma-charge",
        spec["charge"],
        "--uma-spin",
        spec["spin"],
    ]
    if spec.get("environment_types"):
        environment_types = args.data / spec["environment_types"]
        record["inputs"][str(environment_types)] = digest(environment_types)
        common.extend(["--gp-environment-types", environment_types])
    band = cell / "band"
    band.mkdir()
    single_ended = spec["set"] == "birkholz"
    threshold = (
        config["band_stage_force"] if single_ended else config["force_tolerance"]
    )
    maxiter = (
        config["band_stage_max_iterations"]
        if single_ended
        else config["band_max_iterations"]
    )
    command = [
        args.build / "gprn",
        "--reactant",
        reactant,
        "--product",
        product,
        "--nebmode",
        "gp_aie",
        "--use-mmf",
        "false",
        "--nimages",
        config["band_images"],
        "--converged-force",
        threshold,
        "--max-iterations",
        maxiter,
        "--climbing-image",
        "true",
        "--idpp",
        "true",
        "--sidpp",
        "true",
        "--sidpp-geodesic",
        "false",
        "--gp-manifold-chart",
        "false",
        *common,
        "--gp-model-profile",
        "gprd_zbl",
        "--gp-zbl-prior-mean",
        "true",
        "--gp-learn-noise",
        str(config["learn_noise"]).lower(),
        "--seed-full-chain",
        "true",
        "--geometric-spring",
        "false",
        "--spring-constant",
        config["spring_constant"],
        "--ls-prior",
        "true",
        "--hyperparameter-mode",
        config["band_hyper_mode"],
        "--neb-band-engine",
        config["band_engine"],
        "--gp-adaptive-prune",
        "true",
        "--gp-hssvd",
        "true",
        "--linalg-threads",
        1,
        "--seed",
        config["seed"],
        "--gp-observation-archive",
        "auto",
        "--output",
        band / "band.h5",
        "--write-con",
        band / "band.con",
    ]
    record["band"] = execute(command, band, "gprn", args.timeout)
    band_text = (band / "gprn.log").read_text()
    record["band"]["calls"] = oracle_calls(band_text)
    record["band"]["converged"] = "Converged: yes" in band_text
    saddle = cell / "saddle"
    saddle.mkdir()
    record["band"]["peak"] = band_peak(band, reactant, saddle)
    converged = record["band"]["converged"] and record["band"]["returncode"] == 0
    if single_ended:
        write_capnp_params(
            args.params, ROOT / "schema/gprd_params.capnp", saddle / "params.bin"
        )
        record["inputs"][str(args.params)] = digest(args.params)
        command = [
            args.build / "gprd",
            "--pos",
            saddle / "pos.con",
            "--orient",
            saddle / "direction.dat",
            "--config",
            saddle / "params.bin",
            *common,
            "--uncertainty-mode",
            "map",
            "--hyperparameter-mode",
            "scg",
            "--gp-model-profile",
            "gprd_zbl",
            "--gp-zbl-prior-mean",
            "true",
            "--gp-hssvd",
            "true",
            "--gp-no-output-norm",
            "true",
            "--linalg-threads",
            1,
            "--gp-observation-archive",
            "auto",
            "--gp-seed-archive",
            band / "obs-archive",
        ]
        record["dimer"] = execute(command, saddle, "gprd", args.timeout)
        text = (saddle / "gprd.log").read_text()
        record["dimer"]["calls"] = oracle_calls(text)
        matches = re.findall(r"Converged:\s*(yes|no)", text, re.I)
        converged = bool(
            matches
            and matches[-1].lower() == "yes"
            and record["dimer"]["returncode"] == 0
        )
        record["dimer"]["converged"] = converged
        match = re.search(
            r"Final midpoint coordinates \(\d+ atoms\):\s*\n(.*?)End of final midpoint coordinates",
            text,
            re.S,
        )
        if not match:
            raise ValueError("dimer does not report final coordinates")
        coordinates = np.array(
            [[float(v) for v in line.split()] for line in match[1].strip().splitlines()]
        )
        write_positions(reactant, coordinates, saddle / "pos.con")
    record["converged"] = converged
    calls = [record[name]["calls"] for name in ("band", "dimer") if name in record]
    record["search_calls"] = (
        sum(calls) if all(value is not None for value in calls) else None
    )
    engine = args.build / "subprojects/rgpot/CppCore/rgpot/UmaPot/libuma_engine.so"
    validation = execute(
        [
            sys.executable,
            ROOT / "scripts/validate_saddle.py",
            "--geometry",
            saddle / "pos.con",
            "--model",
            model,
            "--uma-engine",
            engine,
            "--uma-charge",
            spec["charge"],
            "--uma-spin",
            spec["spin"],
            "--uma-task",
            spec["task"],
            "--json",
            saddle / "validation.json",
        ],
        saddle,
        "validation",
        args.timeout,
    )
    if validation["returncode"]:
        raise ValueError("native saddle validation failed")
    report = json.loads((saddle / "validation.json").read_text())
    force_key = "force_l2_eV_per_A" if single_ended else "max_force_eV_per_A"
    record["validation"] = report
    reference = (ROOT if spec["set"] == "baker" else args.data) / spec["reference"]
    record["inputs"][str(reference)] = digest(reference)
    atoms = read(reference)
    calculator = UmaEngineCalculator(
        model,
        engine,
        ROOT / "subprojects/rgpot/CppCore/rgpot/rpc/Potentials.capnp",
        charge=spec["charge"],
        spin=spec["spin"],
        task=spec["task"],
    )
    atoms.calc = calculator
    reference_energy = float(atoms.get_potential_energy())
    calculator.close()
    delta = report["energy_eV"] - reference_energy
    record["identity"] = {
        "reference_energy_eV": reference_energy,
        "delta_eV": delta,
        "tolerance_eV": config["identity_energy_tolerance"],
    }
    record["passed"] = bool(
        converged
        and report[force_key] <= config["force_tolerance"]
        and report["n_imaginary"] == 1
        and abs(delta) <= config["identity_energy_tolerance"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).with_name("uma_baker_birkholz.json"),
    )
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=14400)
    args = parser.parse_args()
    for name in ("manifest", "data", "build", "params", "output"):
        setattr(args, name, getattr(args, name).resolve())
    config = json.loads(args.manifest.read_text())
    spec = config["cells"][args.index]
    cell = args.output / spec["set"] / spec["label"]
    cell.mkdir(parents=True, exist_ok=False)
    record = {
        "case": spec,
        "settings": {k: v for k, v in config.items() if k != "cells"},
        "passed": False,
    }
    try:
        run_case(args, config, spec, cell, record)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        dump_json(cell / "result.json", record)
    print(
        json.dumps(
            {
                "label": spec["label"],
                "passed": record["passed"],
                "error": record.get("error"),
            }
        )
    )
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
