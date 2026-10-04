#!/usr/bin/env python3
"""Write an engine-parity reference skeleton (geometry, no energies) from
a .con reactant/product and an optional .xyz saddle.

    engine_parity_skeleton.py CELL MODEL OUT.ref REACTANT.con PRODUCT.con [SADDLE.xyz]

The energies and forces are filled in by `engine_parity --write`.
"""

import sys

Z = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10,
    "Na": 11,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ar": 18,
    "K": 19,
    "Ca": 20,
}
BOX = [25.0, 0, 0, 0, 25.0, 0, 0, 0, 25.0]


def read_con(path):
    """Atoms of the first frame: element line, component line, then rows."""
    lines = [ln.rstrip("\n") for ln in open(path)]
    z, pos = [], []
    i = 0
    while i < len(lines):
        if (
            i + 1 < len(lines)
            and lines[i].strip() in Z
            and lines[i + 1].startswith("Coordinates of Component")
        ):
            symbol = lines[i].strip()
            i += 2
            while i < len(lines) and len(lines[i].split()) >= 3:
                fields = lines[i].split()
                try:
                    xyz = [float(fields[0]), float(fields[1]), float(fields[2])]
                except ValueError:
                    break
                pos += xyz
                z.append(Z[symbol])
                i += 1
        else:
            i += 1
    return z, pos


def order_like(reference_z, z, pos):
    """Reorder (z, pos) to the element sequence of reference_z, or None."""
    if sorted(reference_z) != sorted(z):
        return None
    pools = {}
    for k, zi in enumerate(z):
        pools.setdefault(zi, []).append(k)
    out_z, out_pos = [], []
    for zi in reference_z:
        k = pools[zi].pop(0)
        out_z.append(zi)
        out_pos += pos[3 * k : 3 * k + 3]
    return out_z, out_pos


def read_xyz(path):
    z, pos = [], []
    for line in open(path):
        fields = line.split()
        if len(fields) == 4 and fields[0] in Z:
            z.append(Z[fields[0]])
            pos += [float(x) for x in fields[1:]]
    return z, pos


def main():
    cell, model, out = sys.argv[1:4]
    frames = [("reactant", read_con(sys.argv[4])), ("product", read_con(sys.argv[5]))]
    if len(sys.argv) > 6:
        saddle = order_like(frames[0][1][0], *read_xyz(sys.argv[6]))
        if saddle is not None:
            frames.insert(1, ("saddle", saddle))
    with open(out, "w") as f:
        f.write(f"label {cell}\nmodel {model}\ncharge 0\nspin 1\n")
        for name, (z, pos) in frames:
            f.write(
                f"frame {name}\nn {len(z)}\nbox "
                + " ".join(repr(b) for b in BOX)
                + "\n"
            )
            f.write("z " + " ".join(map(str, z)) + "\n")
            f.write("pos " + " ".join(repr(p) for p in pos) + "\n")
            f.write("energy nan\nforces nan\n")


main()
