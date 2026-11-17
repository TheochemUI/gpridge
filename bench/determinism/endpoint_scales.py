#!/usr/bin/env python3
"""Perturbation scale for each UMA cell endpoint.

The scale is the RMSD a displacement may have and still pass the band's
force tolerance at harmonic order. A displacement d from a minimum with
Cartesian Hessian H has gradient H d, and |H d| <= lambda_max |d|. The
max-atom force tolerance f bounds the Cartesian gradient by f sqrt(N), the
same bound gprn's endpoint match ball uses, so |d| <= f sqrt(N) / lambda_max
and the RMSD |d| / sqrt(N) is at most f / lambda_max.

lambda_max is the largest Cartesian vibrational eigenvalue of the package's
central-difference Hessian at the archived endpoint, with gprn's stencil
step (StencilIndex.h defaultStencilStep, 0.01 A), symmetrized and
projected off rigid motions as EndpointConnectivity.h spectrumAt does. f is
the --converged-force override of run_uma_cells.py.

Runs in the pixi scalapack environment (torch, numpy).

usage: endpoint_scales.py --out scales.json [--cells cells.txt]
                          [--zenodo DIR] [--only CELL ...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from perturb_uma_cells import archived_input, endpoint_paths, read_con, rigid_motions
from run_uma_cells import HERE, OVERRIDES, read_cells

STENCIL_STEP = 0.01


class Forces:
    def __init__(self, package: Path, numbers: list[int]):
        self.model = torch._inductor.aoti_load_package(str(package))
        meta = self.model.get_metadata()
        self.box = float(meta.get("molecular_box", "30.0"))
        self.charge = int(meta.get("charge", "0"))
        self.spin = int(meta.get("spin", "1"))
        self.numbers = numbers
        n = len(numbers)
        src, dst = zip(*[(a, b) for b in range(n) for a in range(n) if a != b])
        self.edges = torch.tensor([src, dst], dtype=torch.long)

    def __call__(self, positions: np.ndarray) -> np.ndarray:
        n = len(self.numbers)
        centred = positions - positions.mean(0) + self.box / 2
        inputs = [
            torch.tensor(centred, dtype=torch.float32),
            torch.tensor(self.numbers, dtype=torch.long),
            torch.eye(3, dtype=torch.float32).mul(self.box).view(1, 3, 3),
            torch.tensor([[True, True, True]]),
            self.edges,
            torch.zeros(self.edges.shape[1], 3, dtype=torch.float32),
            torch.tensor([self.charge]),
            torch.tensor([self.spin]),
            torch.zeros(n, dtype=torch.long),
            torch.tensor([n]),
        ]
        with torch.inference_mode():
            forces = self.model(*inputs)[1]
        return forces.double().numpy().reshape(-1)


def vibrational_spectrum(
    positions: np.ndarray, forces: Forces, step: float
) -> tuple[np.ndarray, float]:
    """Cartesian vibrational eigenvalues and the stencil's resolution.

    The resolution is the largest singular value of the antisymmetric part
    of the raw central-difference Hessian, as in spectrumAt.
    """
    x = positions.reshape(-1)
    dof = x.size
    raw = np.empty((dof, dof))
    for j in range(dof):
        plus, minus = x.copy(), x.copy()
        plus[j] += step
        minus[j] -= step
        raw[:, j] = -(forces(plus.reshape(-1, 3)) - forces(minus.reshape(-1, 3))) / (
            2.0 * step
        )
    hessian = 0.5 * (raw + raw.T)
    resolution = float(np.linalg.svd(0.5 * (raw - raw.T), compute_uv=False)[0])
    u, s, _ = np.linalg.svd(np.array(rigid_motions(positions.tolist())))
    rank = int(np.sum(s > s.max() * dof * np.finfo(float).eps))
    vib = u[:, rank:]
    return np.linalg.eigvalsh(vib.T @ hessian @ vib), resolution


def lambda_max(positions: np.ndarray, forces: Forces, step: float) -> float:
    return float(vibrational_spectrum(positions, forces, step)[0][-1])


def softest_curvature(positions: np.ndarray, forces: Forces, step: float) -> float:
    """Smallest curvature magnitude the stencil resolves, of either sign."""
    values, resolution = vibrational_spectrum(positions, forces, step)
    resolved = np.abs(values[np.abs(values) > resolution])
    return float(resolved.min()) if resolved.size else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cells", type=Path, default=HERE / "cells.txt")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument(
        "--zenodo",
        type=Path,
        default=Path(
            os.environ.get("GPRIDGE_ZENODO_EXTRACT", "/var/tmp/zenodo/extract")
        ),
    )
    args = ap.parse_args()
    torch.set_num_threads(1)
    cells = args.only if args.only else read_cells(args.cells)
    tolerance = float(OVERRIDES["--converged-force"])
    record = json.loads(args.out.read_text()) if args.out.exists() else {}
    record["force_tolerance"] = tolerance
    record["stencil_step"] = STENCIL_STEP
    record.setdefault("cells", {})
    root = args.zenodo.resolve()
    for cell in cells:
        if cell in record["cells"]:
            continue
        entry = {}
        for role, path in endpoint_paths(root, cell).items():
            con = read_con(path)
            forces = Forces(archived_input(root, cell, "--model"), con.numbers)
            lam = lambda_max(np.array(con.positions), forces, STENCIL_STEP)
            entry[role] = {
                "lambda_max": lam,
                "rmsd": tolerance / lam,
                "atoms": len(con.numbers),
            }
        record["cells"][cell] = entry
        print(cell, json.dumps(entry), flush=True)
        args.out.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
