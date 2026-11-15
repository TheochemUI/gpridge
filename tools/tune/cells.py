# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Baker and Birkholz cells for one global factor set.

Charge and spin are read from the campaign records, not typed here.
Baker follows bench/baselines/relax_baker_endpoints_uma.py, which is the
parity-validated table. Birkholz follows bench_data/birkholz/census.json.
bench/terra/uma_baker_birkholz.json must agree with both.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TERRA = ROOT / "bench" / "terra" / "uma_baker_birkholz.json"
BAKER_TABLE = ROOT / "bench" / "baselines" / "relax_baker_endpoints_uma.py"
BIRKHOLZ_CENSUS = ROOT / "bench_data" / "birkholz" / "census.json"
# The base commit names the split. It is not a fitted constant.
SPLIT_SEED = 0x257CD114
HELD_OUT_ALWAYS = ("11_grignard", "16_oxirane")
TRAIN_BIRKHOLZ = 4


@dataclass(frozen=True)
class Cell:
    label: str
    board: str
    charge: int
    spin: int
    box: float
    reactant: Path
    product: Path
    split: str


def _baker_table() -> dict[str, tuple[int, int]]:
    text = BAKER_TABLE.read_text()
    pairs = dict(
        (label, (int(charge), int(spin)))
        for label, charge, spin in re.findall(
            r'"([0-9]{2}_[^"]+)":\s*\((-?\d+),\s*(\d+)\)', text
        )
    )
    if "DEFAULT_CHARGE_SPIN = (0, 1)" not in text:
        raise RuntimeError("Baker charge table has no (0, 1) default")
    return pairs


def _birkholz_census() -> dict[str, tuple[int, int]]:
    document = json.loads(BIRKHOLZ_CENSUS.read_text())
    return {
        row["label"]: (int(row["charge"]), int(row["spin"]))
        for row in document["systems"]
    }


def load_cells() -> list[Cell]:
    baker = _baker_table()
    birkholz = _birkholz_census()
    document = json.loads(TERRA.read_text())
    cells: list[Cell] = []
    for row in document["cells"]:
        label = row["label"]
        board = row["set"]
        charge = int(row["charge"])
        spin = int(row["spin"])
        if board == "baker":
            expected = baker.get(label, (0, 1))
            reactant = (
                ROOT / "bench_data" / "baker" / "endpoints-irc" / label / "reactant.con"
            )
            product = (
                ROOT / "bench_data" / "baker" / "endpoints-irc" / label / "product.con"
            )
        elif board == "birkholz":
            expected = birkholz[label]
            reactant = ROOT / "bench_data" / "birkholz" / label / "initial.xyz"
            product = reactant
        else:
            raise RuntimeError(f"unknown board {board}")
        if (charge, spin) != expected:
            raise RuntimeError(
                f"{label} terra charge/spin {(charge, spin)} != {expected}"
            )
        if row["task"] != "omol":
            raise RuntimeError(f"{label} task is {row['task']}, not omol")
        cells.append(
            Cell(
                label=label,
                board=board,
                charge=charge,
                spin=spin,
                box=float(row["box"]),
                reactant=reactant,
                product=product,
                split="",
            )
        )
    return cells


def assign_splits(cells: list[Cell]) -> list[Cell]:
    """Seeded half of the 24 Baker cells, plus four Birkholz cells.

    Oxirane and Grignard stay in the held-out set. The generator is
    numpy's Generator so the half does not depend on hash randomisation.
    """
    baker = sorted(cell.label for cell in cells if cell.board == "baker")
    if len(baker) != 24:
        raise RuntimeError(f"expected 24 Baker cells, found {len(baker)}")
    pool = sorted(
        cell.label
        for cell in cells
        if cell.board == "birkholz" and cell.label not in HELD_OUT_ALWAYS
    )
    rng = np.random.default_rng(SPLIT_SEED)
    train_baker = set(rng.choice(baker, size=len(baker) // 2, replace=False))
    train_birk = set(rng.choice(pool, size=TRAIN_BIRKHOLZ, replace=False))
    assigned: list[Cell] = []
    for cell in cells:
        if cell.label in HELD_OUT_ALWAYS:
            split = "heldout"
        elif cell.label in train_baker or cell.label in train_birk:
            split = "train"
        else:
            split = "heldout"
        assigned.append(
            Cell(
                label=cell.label,
                board=cell.board,
                charge=cell.charge,
                spin=cell.spin,
                box=cell.box,
                reactant=cell.reactant,
                product=cell.product,
                split=split,
            )
        )
    return assigned
