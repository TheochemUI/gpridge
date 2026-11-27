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
    """Element symbols of the first frame, via readcon."""
    import readcon

    frame = readcon.read_chemfiles(p)[0]
    return [atom.symbol for atom in frame.atoms]


def write_found(path, symbols, coords):
    """Write one geometry as CON, one atom id per row."""
    import readcon

    atoms = [
        readcon.Atom(symbol, float(xyz[0]), float(xyz[1]), float(xyz[2]), atom_id=index)
        for index, (symbol, xyz) in enumerate(zip(symbols, coords))
    ]
    frame = readcon.ConFrame(
        cell=[0.0, 0.0, 0.0], angles=[90.0, 90.0, 90.0], atoms=atoms
    )
    readcon.write_con(path, [frame])


def main():
    outdir = os.path.expanduser("~/ira_con")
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
                        r"Max-energy image index: (\d+)",
                        open(log, errors="ignore").read(),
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
            write_found(os.path.join(outdir, "%s__%s.con" % (tag, s)), sy, g)
    print("written", len(os.listdir(outdir)))


if __name__ == "__main__":
    main()
