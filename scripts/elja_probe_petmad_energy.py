#!/usr/bin/env python3
"""Compare PET-MAD-S total energy on Hermes fixtures to harvested campaign E."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_con_positions(path: Path):
    """eOn .con: per-species symbol header then x y z [frozen] [index]."""
    symbol_z = {
        "H": 1,
        "C": 6,
        "N": 7,
        "O": 8,
        "F": 9,
        "P": 15,
        "S": 16,
        "CL": 17,
        "CL": 17,
        "BR": 35,
        "I": 53,
    }
    positions = []
    numbers = []
    current_z = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line in symbol_z:
            current_z = symbol_z[line]
            continue
        if line.startswith("Coordinates"):
            continue
        parts = line.split()
        if current_z is None or len(parts) < 3:
            continue
        try:
            xyz = [float(parts[0]), float(parts[1]), float(parts[2])]
        except ValueError:
            continue
        positions.append(xyz)
        numbers.append(current_z)
    if not positions:
        raise SystemExit(f"could not parse atom lines from {path}")
    return numbers, positions


def eval_metatomic(model_path: Path, numbers, positions):
    import torch
    from metatomic.torch import AtomisticModel, load_atomistic_model
    from metatomic.torch import System

    model = load_atomistic_model(str(model_path))
    types = torch.tensor(numbers, dtype=torch.int32)
    pos = torch.tensor(positions, dtype=torch.float64)
    cell = torch.zeros((3, 3), dtype=torch.float64)
    pbc = torch.tensor([False, False, False])
    system = System(types, pos, cell, pbc)
    outputs = model([system], {"energy": model.capabilities.outputs["energy"]})
    energy = outputs["energy"].block().values
    return float(energy.sum().item()), tuple(energy.shape)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument(
        "--model",
        type=Path,
        default=None,
        help="PET-MAD checkpoint. Default: bench_data/petmad/pet-mad-s-v1.5.0.pt",
    )
    args = p.parse_args()
    model = args.model or (
        args.repo / "bench_data/petmad/pet-mad-s-v1.5.0.pt"
    )
    hermes = args.repo / "bench_data/hermes"
    results = args.repo / "bench/repro/results/paper_hssvd_full_oie_np16"
    cells = [
        ("hermes_doublet_016", "doublet", "016"),
        ("hermes_singlet_000", "singlet", "000"),
        ("hermes_singlet_001", "singlet", "001"),
        ("hermes_doublet_209", "doublet", "209"),
        ("hermes_doublet_187", "doublet", "187"),
        ("hermes_singlet_127", "singlet", "127"),
    ]
    print(f"model={model} exists={model.exists()}")
    for cell, spin, mid in cells:
        con = hermes / spin / mid / "pos.con"
        harvested = None
        jp = results / cell / "map_scg_hssvd_nonorm/np16/trial1/run.json"
        if jp.exists():
            harvested = json.loads(jp.read_text()).get("endpoint_eV")
        if not con.exists():
            print(f"{cell} missing {con}")
            continue
        numbers, positions = load_con_positions(con)
        energy, shape = eval_metatomic(model, numbers, positions)
        n = len(numbers)
        print(
            f"{cell} natoms={n} model_E={energy:.6f} shape={shape} "
            f"per_atom={energy/n:.6f} harvested={harvested} "
            f"ratio_h_over_model="
            f"{(harvested / energy) if harvested and energy else 'na'}"
        )


if __name__ == "__main__":
    main()
