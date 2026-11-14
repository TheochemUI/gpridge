import subprocess
import os
import math
import re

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
    m = re.search(r"DATA \{(.*?)\}", out, re.S)
    if not m:
        return None
    v = [float(x) for x in m.group(1).replace("\n", " ").split(",") if x.strip()]
    return [tuple(v[i : i + 3]) for i in range(0, len(v), 3)]


def xyz(p):
    """Symbols and coordinates of the first frame, via readcon."""
    import readcon

    frame = readcon.read_chemfiles(p)[0]
    symbols = [atom.symbol for atom in frame.atoms]
    coords = [tuple(float(value) for value in row) for row in frame.xyz]
    return symbols, coords


def spec(co):
    d = []
    for i in range(len(co)):
        for j in range(i + 1, len(co)):
            d.append(math.sqrt(sum((co[i][k] - co[j][k]) ** 2 for k in range(3))))
    return sorted(d)


def main():
    for sysname in sorted(os.listdir(os.path.expanduser("~/uma_fixboard"))):
        log = os.path.expanduser("~/uma_fixboard/%s/run.log" % sysname)
        h5 = os.path.expanduser("~/uma_fixboard/%s/gpr_neb_out.h5" % sysname)
        ref = os.path.join(R, "bench_data/baker/reference_saddles", sysname + ".xyz")
        if not (os.path.exists(h5) and os.path.exists(ref)):
            continue
        try:
            idx = int(
                re.search(r"Max-energy image index: (\d+)", open(log).read()).group(1)
            )
        except Exception:
            continue
        g = h5pos(h5, idx)
        if not g:
            continue
        sy, c = xyz(ref)
        if len(g) != len(c):
            print("%-22s ATOM COUNT %d vs %d" % (sysname, len(g), len(c)))
            continue
        a, b = spec(g), spec(c)
        md = max(abs(x - y) for x, y in zip(a, b))
        rms = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))
        print(
            "%-22s natoms=%-3d dist-spectrum rms=%.4f max=%.4f  %s"
            % (sysname, len(g), rms, md, "SAME" if md < 0.15 else "DIFFERENT")
        )


if __name__ == "__main__":
    main()
