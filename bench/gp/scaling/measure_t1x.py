#!/usr/bin/env python3
"""Largest Transition1x reactions, via the Grambow geometries T1x was built from.

Transition1x is those reactions re-run with NEB. The stationary endpoints
are the Grambow ωB97X-D3 set: at most seven heavy atoms, and on this
archive at most 23 atoms once hydrogens are counted. That is inside the
44-cell range (grignard is 37), so this file checks the T1x ceiling
rather than a new size regime.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

from measure_scaling import (
    path_images,
    record_sample,
    reference_pack,
    write_csv,
)

ZIP = Path("/tmp/qml-reactions.zip")
# The five 23-atom reactions and one 21-atom reaction, the top of the
# archive's atom-count distribution (5 molecules at 23, 75 at 21).
IDS = ("011681", "011680", "011679", "011678", "011677", "011599")


def read_xyz(text: str):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    n = int(lines[0])
    body = lines[-n:]
    elements = []
    pos = []
    for line in body:
        parts = line.split()
        elements.append(parts[0])
        pos.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.asarray(pos), elements


def main():
    out = Path(__file__).resolve().parent / "out"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    z = zipfile.ZipFile(ZIP)
    for ident in IDS:
        reactant, el_r = read_xyz(
            z.read(f"data/grambow-barriers/xyz/reactant_{ident}.xyz").decode()
        )
        product, el_p = read_xyz(
            z.read(f"data/grambow-barriers/xyz/product_{ident}.xyz").decode()
        )
        if el_r != el_p:
            raise RuntimeError(f"{ident}: atom map differs")
        images = path_images(reactant, None, product, 21)
        inv, active = reference_pack(images, el_r)
        record_sample(
            rows,
            system=f"t1x_{ident}",
            family="transition1x",
            kind="size",
            n_atoms=reactant.shape[0],
            n_geom=21,
            images=images,
            elements=el_r,
            inv_l2=inv,
            active=active,
            with_joint=True,
        )
    write_csv(out / "t1x_size.csv", rows)


if __name__ == "__main__":
    main()
