#!/usr/bin/env python3
"""Evaluate one UMA AOTI package repeatedly on one geometry.

A package that gives two outputs for one input makes every gprn search
on it irreproducible, whatever the search argv. The archived packages
repeat bit for bit. A package exported with ``OMP_NUM_THREADS`` above 1
by an exporter without the deterministic AOTI export does not. That
export is ``ef558571`` in the pinned rgpot ``69cc22c3``.

usage: check_package.py PACKAGE.pt2 GEOMETRY.con [repeats]
Exit 0 when every repeat hashes the same, 1 otherwise.
"""

from __future__ import annotations

import hashlib
import sys

import readcon


def read_con(path: str):
    atoms = readcon.read_first_frame(path).to_ase()
    return atoms.positions, atoms.numbers


def main() -> int:
    import torch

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
