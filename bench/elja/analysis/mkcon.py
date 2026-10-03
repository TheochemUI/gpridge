import re
import sys
import subprocess

E = "/users/home/rog32/wt/gpr_optim/uma-ua/.pixi/envs/scalapack"
R = "/users/home/rog32/wt/gpr_optim/elja-final"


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


tmpl, h5, idx, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
pos = h5pos(h5, idx)
L = open(tmpl).read().split("\n")
res = []
k = 0
i = 0
while i < len(L):
    line = L[i]
    res.append(line)
    if line.startswith("Coordinates of Component"):
        i += 1
        while (
            i < len(L)
            and L[i].strip()
            and not L[i].startswith("Coordinates")
            and re.match(r"^\s*-?\d", L[i])
        ):
            parts = L[i].split()
            tail = " ".join(parts[3:]) if len(parts) > 3 else "0    0"
            res.append(
                "  %.17f    %.17f    %.17f %s" % (pos[k][0], pos[k][1], pos[k][2], tail)
            )
            k += 1
            i += 1
        continue
    i += 1
assert k == len(pos), "wrote %d of %d" % (k, len(pos))
open(out, "w").write("\n".join(res))
print("wrote", out, "natoms", k)
