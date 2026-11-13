import subprocess
import re
import math
import os
import sys

E = os.path.expanduser("~/wt/gpr_optim/uma-ua/.pixi/envs/scalapack")
R = os.path.expanduser("~/wt/gpr_optim/elja-final")
sysname = sys.argv[1]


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


def xyz(p):
    L = open(p).read().split("\n")
    n = int(L[0].split()[0])
    sy = []
    co = []
    for row in L[2 : 2 + n]:
        w = row.split()
        sy.append(w[0])
        co.append(tuple(float(x) for x in w[1:4]))
    return sy, co


log = os.path.expanduser("~/uma_rest/%s/run.log" % sysname)
h5 = os.path.expanduser("~/uma_rest/%s/gpr_neb_out.h5" % sysname)
idx = int(re.search(r"Max-energy image index: (\d+)", open(log).read()).group(1))
g = h5pos(h5, idx)
sy, c = xyz(os.path.join(R, "bench_data/baker/reference_saddles", sysname + ".xyz"))


def d(a, b):
    return math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3)))


print("=== %s  (saddle = image %d) ===" % (sysname, idx))
for tag, co in (("FOUND", g), ("REFERENCE", c)):
    print(tag)
    for i, p in enumerate(co):
        print("  %-2s %8.4f %8.4f %8.4f" % (sy[i], p[0], p[1], p[2]))
    print(
        "  bonds:",
        ", ".join(
            "%s%d-%s%d %.3f" % (sy[i], i, sy[j], j, d(co[i], co[j]))
            for i in range(len(co))
            for j in range(i + 1, len(co))
            if d(co[i], co[j]) < 2.2
        ),
    )
