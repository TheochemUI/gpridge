# /// script
# requires-python = ">=3.11"
# dependencies = ["ase>=3.23", "numpy"]
# ///
"""Build single-ended dimer inputs for the Birkholz-Schlegel set.

gprd takes a starting geometry, an initial mode and a settings blob. The
Birkholz deposit gives reactant, product and a reference transition
state, so the single-ended test is the recovery question: displaced off
the known saddle, does the search return to it.

Starting from a reactant minimum instead would test something else. A
minimum-mode search launched from a basin wanders until it meets a ridge,
so the run would measure how far the reactant sits from any saddle rather
than whether this implementation converges to the one the reference
names. The recovery framing is also what makes ``ts.xyz`` usable as
ground truth for an IRA comparison afterwards.

Both knobs are explicit and seeded, because a displacement magnitude
chosen quietly becomes a parameter nobody can see: too small and every
method looks perfect, too large and the reference saddle stops being the
nearest one.
"""

import argparse
import pathlib
import shutil
import sys

import numpy as np
from ase.io import read, write


def displaced(atoms, rng, rms):
    """TS displaced by a random direction of the requested RMS, in A."""
    d = rng.normal(size=(len(atoms), 3))
    d -= d.mean(axis=0)  # no net translation; a rigid shift is not a test
    scale = rms / np.sqrt((d**2).sum() / len(atoms))
    out = atoms.copy()
    out.set_positions(atoms.get_positions() + scale * d)
    return out, scale * d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=pathlib.Path,
                    default=pathlib.Path("bench_data/birkholz"))
    ap.add_argument("--dst", type=pathlib.Path,
                    default=pathlib.Path("bench_data/birkholz/single_ended"))
    ap.add_argument("--params", type=pathlib.Path, required=True,
                    help="settings blob copied verbatim into every cell")
    ap.add_argument("--rms", type=float, default=0.25,
                    help="RMS displacement off the reference TS, Angstrom")
    ap.add_argument("--seed", type=int, default=20260825)
    ap.add_argument("--mode", choices=["random", "antidisplacement"],
                    default="antidisplacement",
                    help="initial dimer mode: an independent random "
                         "direction, or the direction back toward the TS")
    a = ap.parse_args()

    systems = sorted(p for p in a.src.iterdir()
                     if p.is_dir() and (p / "ts.xyz").exists())
    if not systems:
        print(f"no systems under {a.src}", file=sys.stderr)
        return 1

    rows = []
    for i, s in enumerate(systems):
        ts = read(s / "ts.xyz", index="-1")
        # Per-cell stream so adding or reordering systems does not change
        # the displacement any other cell receives.
        rng = np.random.default_rng([a.seed, i])
        start, delta = displaced(ts, rng, a.rms)

        if a.mode == "antidisplacement":
            mode = -delta
        else:
            mode = rng.normal(size=(len(ts), 3))
            mode -= mode.mean(axis=0)
        mode = mode / np.linalg.norm(mode)

        cell = a.dst / s.name
        cell.mkdir(parents=True, exist_ok=True)
        write(cell / "pos.con", start, format="eon")
        np.savetxt(cell / "direction.dat", mode, fmt="%.10e")
        shutil.copyfile(a.params, cell / "params.bin")
        shutil.copyfile(s / "ts.xyz", cell / "ts_reference.xyz")
        for f in ("chg", "mult"):
            shutil.copyfile(s / f, cell / f)

        rows.append((s.name, len(ts), float(np.sqrt((delta**2).sum() / len(ts)))))

    for label, n, rms in rows:
        print("  %-22s natoms=%-3d rms=%.3f A" % (label, n, rms))
    print(f"wrote {len(rows)} single-ended cells into {a.dst}")
    print(f"seed={a.seed} rms={a.rms} mode={a.mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
