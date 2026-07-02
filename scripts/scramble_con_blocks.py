#!/usr/bin/env python3
"""Scramble a single-frame .con by reordering its per-element blocks.

Validation helper for gprn --endpoint-assign: produces a product file
whose atom ordering differs from the reactant (the .con format groups
atoms by element, so a permutation of the element blocks permutes the
parsed atom order) while every atom keeps its own coordinate line, i.e.
ids follow the atoms.

Usage: scramble_con_blocks.py in.con out.con [comma-separated block order]
"""

import sys


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    lines = open(src).read().splitlines()
    hdr = lines[:9]
    ntypes = int(lines[6].split()[0])
    counts = [int(x) for x in lines[7].split()]
    masses = lines[8].split()
    blocks = []
    i = 9
    for t in range(ntypes):
        sym = lines[i]
        comment = lines[i + 1]
        atoms = lines[i + 2 : i + 2 + counts[t]]
        blocks.append((sym, comment, atoms, masses[t], counts[t]))
        i += 2 + counts[t]
    if len(sys.argv) > 3:
        order = [int(x) for x in sys.argv[3].split(",")]
    else:
        order = list(range(1, ntypes)) + [0]  # rotate the blocks
    assert sorted(order) == list(range(ntypes)), "order must permute blocks"
    new_counts = " ".join(str(blocks[o][4]) for o in order)
    new_masses = " ".join(blocks[o][3] for o in order)
    out = hdr[:7] + [new_counts, new_masses]
    for o in order:
        sym, comment, atoms, _, _ = blocks[o]
        out += [sym, comment] + atoms
    open(dst, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
