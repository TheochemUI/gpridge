# /// script
# requires-python = ">=3.11"
# dependencies = ["ase>=3.23"]
# ///
"""Emit a census and geometry directory for the Birkholz-Schlegel set.

The mint_uma rule is driven by two things and owns nothing else: a census
mapping label to charge and spin, and a directory holding one
``<label>.xyz`` per system for the exporter to trace the neighbour graph
at. Producing both here means the Birkholz set joins the existing
workflow instead of acquiring a parallel minting path.

The geometry handed to the exporter is the reference transition state,
not the displaced start. A package traces the graph at one geometry and
is valid while the search stays inside it, so tracing at the saddle keeps
the whole recovery trajectory inside the graph the package was built for.
Tracing at a displaced start would put the target on the edge of validity
for exactly the cells that travel furthest.

The multiplicity in the deposit is a spin multiplicity; the census field
the mint rule reads is named spin and is used the same way the Hermes
census uses it, so it is copied across unchanged rather than converted.
"""

import argparse
import json
import pathlib
import shutil
import sys

from ase.io import read


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=pathlib.Path,
                    default=pathlib.Path("bench_data/birkholz"))
    ap.add_argument("--census", type=pathlib.Path,
                    default=pathlib.Path("bench_data/birkholz/census.json"))
    ap.add_argument("--geom-dir", type=pathlib.Path,
                    default=pathlib.Path("bench_data/birkholz/geom"))
    a = ap.parse_args()

    systems = sorted(p for p in a.src.iterdir()
                     if p.is_dir() and (p / "ts.xyz").exists())
    if not systems:
        print(f"no systems under {a.src}", file=sys.stderr)
        return 1

    a.geom_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in systems:
        ts = read(s / "ts.xyz", index="-1")
        charge = int((s / "chg").read_text().strip())
        spin = int((s / "mult").read_text().strip())
        shutil.copyfile(s / "ts.xyz", a.geom_dir / f"{s.name}.xyz")
        rows.append({
            "label": s.name,
            "charge": charge,
            "spin": spin,
            "formula": ts.get_chemical_formula(),
            "natoms": len(ts),
            "source": f"birkholz/{s.name}/ts.xyz",
        })

    doc = {
        "n_systems": len(rows),
        "set": "birkholz-schlegel",
        "reference_level": "wB97X-V/def2-TZVP",
        "provenance": "doi:10.5281/zenodo.12735424 (MIT); set from "
                      "doi:10.1002/jcc.23910",
        "systems": rows,
    }
    a.census.write_text(json.dumps(doc, indent=1) + "\n")

    widest = max(rows, key=lambda r: r["natoms"])
    print(f"census: {len(rows)} systems -> {a.census}")
    print(f"geometries -> {a.geom_dir}")
    print(f"largest: {widest['label']} {widest['formula']} "
          f"({widest['natoms']} atoms) -- check molecular_box covers it")
    charged = [r["label"] for r in rows if r["charge"] != 0]
    if charged:
        print("charged systems:", " ".join(charged))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
