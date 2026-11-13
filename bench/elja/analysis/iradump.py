import subprocess
import re
import os

E = os.path.expanduser("~/wt/gpr_optim/uma-ua/.pixi/envs/scalapack")
R = os.path.expanduser("~/wt/gpr_optim/elja-final")


def h5pos(f, idx):
    try:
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
    except Exception:
        return None


def refsyms(p):
    L = open(p).read().split("\n")
    n = int(L[0].split()[0])
    return [row.split()[0] for row in L[2 : 2 + n]]


outdir = os.path.expanduser("~/ira_xyz")
os.makedirs(outdir, exist_ok=True)
for base in (
    os.path.expanduser("~/uma_fixboard"),
    os.path.expanduser("~/uma_rest"),
    os.path.expanduser("~/uma_aie"),
):
    tag = os.path.basename(base).replace("uma_", "")
    if not os.path.isdir(base):
        continue
    for s in sorted(os.listdir(base)):
        log = os.path.join(base, s, "run.log")
        h5 = os.path.join(base, s, "gpr_neb_out.h5")
        ref = os.path.join(R, "bench_data/baker/reference_saddles", s + ".xyz")
        if not (os.path.exists(log) and os.path.exists(h5) and os.path.exists(ref)):
            continue
        try:
            idx = int(
                re.search(
                    r"Max-energy image index: (\d+)", open(log, errors="ignore").read()
                ).group(1)
            )
        except Exception:
            continue
        g = h5pos(h5, idx)
        if not g:
            continue
        sy = refsyms(ref)
        if len(sy) != len(g):
            continue
        with open(os.path.join(outdir, "%s__%s.xyz" % (tag, s)), "w") as fh:
            fh.write("%d\nfound\n" % len(g))
            for k, p in enumerate(g):
                fh.write("%s %.6f %.6f %.6f\n" % (sy[k], p[0], p[1], p[2]))
print("written", len(os.listdir(outdir)))
