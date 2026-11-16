#!/usr/bin/env python3
"""Evaluate one UMA AOTI package repeatedly on one geometry.

A package that gives two outputs for one input makes every gprn search
on it irreproducible, whatever the search argv. The archived packages
repeat bit for bit; a package exported with ``OMP_NUM_THREADS`` above 1
by an exporter without ``aoti-deterministic-export.patch`` does not.

usage: check_package.py PACKAGE.pt2 GEOMETRY.con [repeats]
Exit 0 when every repeat hashes the same, 1 otherwise.
"""

from __future__ import annotations

import hashlib
import sys

import numpy as np
import torch

SYMBOLS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "Si": 14, "P": 15, "S": 16, "Cl": 17}


def read_con(path: str) -> tuple[np.ndarray, list[int]]:
    lines = open(path).read().split("\n")
    ntypes = int(lines[6].split()[0])
    counts = [int(x) for x in lines[7].split()[:ntypes]]
    pos, z, i = [], [], 9
    for t in range(ntypes):
        symbol = lines[i].split()[0]
        i += 2
        for _ in range(counts[t]):
            pos.append([float(v) for v in lines[i].split()[:3]])
            z.append(SYMBOLS[symbol])
            i += 1
    return np.array(pos), z


def main() -> int:
    package, geometry = sys.argv[1], sys.argv[2]
    repeats = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    torch.set_num_threads(1)
    pos, z = read_con(geometry)
    model = torch._inductor.aoti_load_package(package)
    box = float(model.get_metadata().get("molecular_box", "30.0"))
    pos = pos - pos.mean(0) + box / 2
    n = len(z)
    src, dst = zip(*[(a, b) for b in range(n) for a in range(n) if a != b])
    inputs = [
        torch.tensor(pos, dtype=torch.float32),
        torch.tensor(z, dtype=torch.long),
        torch.eye(3, dtype=torch.float32).mul(box).view(1, 3, 3),
        torch.tensor([[True, True, True]]),
        torch.tensor([src, dst], dtype=torch.long),
        torch.zeros(len(src), 3, dtype=torch.float32),
        torch.tensor([int(model.get_metadata().get("charge", "0"))]),
        torch.tensor([int(model.get_metadata().get("spin", "1"))]),
        torch.zeros(n, dtype=torch.long),
        torch.tensor([n]),
    ]
    digests = set()
    with torch.inference_mode():
        for r in range(repeats):
            energy, forces = model(*[x.clone() for x in inputs])[:2]
            digest = hashlib.sha256(
                energy.numpy().tobytes() + forces.contiguous().numpy().tobytes()
            ).hexdigest()[:16]
            digests.add(digest)
            print(r, digest, float(energy))
    print("repeats" if len(digests) == 1 else f"DIFFERS: {len(digests)} outputs")
    return 0 if len(digests) == 1 else 1


if __name__ == "__main__":
    sys.exit(main())
