import os
import re
import sys
import subprocess

import readcon

E = os.path.expanduser("~/wt/gpr_optim/uma-ua/.pixi/envs/scalapack")
R = os.path.expanduser("~/wt/gpr_optim/elja-final")


def h5pos(f, idx):
    out = subprocess.run(
        [
            E + "/bin/h5dump",
            "-d",
            "/converged/%d/positions" % idx,
            "-y",
            "-w",
            "100000",
            f,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    ).stdout
    v = [
        float(x)
        for x in re.search(r"DATA \{(.*?)\}", out, re.S)
        .group(1)
        .replace("\n", " ")
        .split(",")
        if x.strip()
    ]
    return [tuple(v[i : i + 3]) for i in range(0, len(v), 3)]


def apply_positions(tmpl, pos, out):
    frames = readcon.read_con(str(tmpl))
    atoms = [atom for frame in frames for atom in frame.atoms]
    assert len(atoms) == len(pos), "wrote %d of %d" % (len(atoms), len(pos))
    for atom, xyz in zip(atoms, pos):
        atom.x = float(xyz[0])
        atom.y = float(xyz[1])
        atom.z = float(xyz[2])
    readcon.write_con(str(out), frames, precision=17)
    return len(atoms)


if __name__ == "__main__":
    tmpl, h5, idx, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    pos = h5pos(h5, idx)
    n = apply_positions(tmpl, pos, out)
    print("wrote", out, "natoms", n)
