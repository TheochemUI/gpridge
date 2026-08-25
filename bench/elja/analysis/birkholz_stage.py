# /// script
# requires-python = ">=3.11"
# dependencies = ["ase>=3.23"]
# ///
"""Stage the Birkholz-Schlegel set into the layout gprn/gprd expect.

The deposit ships, per system, a two-frame ``initial.xyz`` holding the
reactant then the product, a ``ts.xyz`` reference, and ``chg``/``mult``.
gprn takes two separate ``.con`` files and gprd takes one, so the frames
are split and written through ASE's eon writer rather than by hand: the
con format carries a component/mass block that is easy to get subtly
wrong, and a wrong mass silently changes nothing visible until a
mass-weighted step behaves oddly.

Cells are molecular. The deposit carries no cell, and a zero box is what
the Baker endpoints in this repository use, so the same convention is
kept here instead of inventing a vacuum box whose size would become a
silent parameter.
"""

import argparse
import pathlib
import sys

from ase.io import read, write


def stage_one(src: pathlib.Path, dst: pathlib.Path) -> dict:
    frames = read(src / "initial.xyz", index=":")
    if len(frames) != 2:
        raise ValueError(f"{src.name}: expected 2 frames, got {len(frames)}")
    ts = read(src / "ts.xyz", index="-1")
    charge = int((src / "chg").read_text().strip())
    mult = int((src / "mult").read_text().strip())

    dst.mkdir(parents=True, exist_ok=True)
    reactant, product = frames
    for atoms, name in ((reactant, "reactant.con"), (product, "product.con"),
                        (ts, "ts.con")):
        write(dst / name, atoms, format="eon")
    # xyz kept alongside so IRA comparison needs no back-conversion.
    write(dst / "ts.xyz", ts, format="xyz")
    (dst / "chg").write_text(f"{charge}\n")
    (dst / "mult").write_text(f"{mult}\n")

    return {
        "label": src.name,
        "natoms": len(ts),
        "charge": charge,
        "mult": mult,
        "formula": ts.get_chemical_formula(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=pathlib.Path,
                    default=pathlib.Path("bench_data/birkholz"))
    ap.add_argument("--dst", type=pathlib.Path,
                    default=pathlib.Path("bench_data/birkholz/staged"))
    a = ap.parse_args()

    systems = sorted(p for p in a.src.iterdir()
                     if p.is_dir() and (p / "initial.xyz").exists())
    if not systems:
        print(f"no systems under {a.src}", file=sys.stderr)
        return 1

    rows = []
    for s in systems:
        try:
            rows.append(stage_one(s, a.dst / s.name))
        except Exception as exc:  # a bad cell is a data point, not a stop
            print(f"  {s.name}: FAILED {type(exc).__name__}: {exc}",
                  file=sys.stderr)

    for r in rows:
        print("  %-22s %-12s natoms=%-3d charge=%-3d mult=%d"
              % (r["label"], r["formula"], r["natoms"], r["charge"], r["mult"]))
    print(f"staged {len(rows)} of {len(systems)} systems into {a.dst}")
    return 0 if len(rows) == len(systems) else 1


if __name__ == "__main__":
    raise SystemExit(main())
