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

import readcon


def reorder_element_blocks(atoms, order=None):
    """Permute whole element blocks. Default order is 1..n-1, 0.

    Blocks are consecutive runs of one symbol, which is how readcon
    returns a .con. The same Atom objects move, so ids stay on them.
    """
    blocks = []
    for atom in atoms:
        if blocks and atom.symbol == blocks[-1][0].symbol:
            blocks[-1].append(atom)
        else:
            blocks.append([atom])
    ntypes = len(blocks)
    if order is None:
        order = list(range(1, ntypes)) + [0]
    assert sorted(order) == list(range(ntypes)), "order must permute blocks"
    reordered = []
    for index in order:
        reordered.extend(blocks[index])
    return reordered


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    order = None
    if len(sys.argv) > 3:
        order = [int(part) for part in sys.argv[3].split(",")]
    frames = readcon.read_con(src)
    for frame in frames:
        frame.atoms[:] = reorder_element_blocks(frame.atoms, order)
    readcon.write_con(dst, frames)
    with open(dst, encoding="utf-8") as handle:
        sys.stdout.write(handle.read())


if __name__ == "__main__":
    main()
