#!/usr/bin/env python3
"""Statistical gate over perturbed repeats of the UMA cells.

usage: compare_perturbed.py --base A0.csv A1.csv ... --candidate B0.csv B1.csv ...
                            [--cells FILE] [--json OUT]

Each CSV is one perturb_uma_cells.py run: one arm, one seed, every cell.
Both arms must cover the same seeds and cells, on the same displaced
endpoints. The candidate passes when all three hold:

1. Its oracle calls summed over cells and seeds are fewer, and its search
   time summed over cells and seeds is lower than the base's by more than
   the base's spread (largest minus smallest per-seed total).
2. Wherever both arms converge, the saddles match: the same pair of IRC
   end bond graphs, and saddle energy and geometry inside the window the
   force tolerance f implies. A saddle converged to f lies within
   f / |kappa| RMSD and N f^2 / (2 |kappa|) energy of the stationary point,
   kappa being the IRC saddle curvature, so two saddles may differ by the
   sum of their two windows (the harmonic window of the Transition1x
   perturbation holdout, and gprn's endpoint match ball).
3. For every cell, the candidate has at least as many connected IRC
   certificates as the base.

Exit 0 on a pass, 1 on a fail, 2 on unusable input.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from run_uma_cells import HERE, OVERRIDES, read_cells


def load(paths: list[Path], cells: list[str]) -> dict[tuple[int, str], dict]:
    rows: dict[tuple[int, str], dict] = {}
    for path in paths:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = (int(row["seed"]), row["cell"])
                if key in rows:
                    raise ValueError(f"{path}: duplicate seed {key[0]} cell {key[1]}")
                rows[key] = row
    seeds = sorted({s for s, _ in rows})
    expected = {(s, c) for s in seeds for c in cells}
    if not rows or set(rows) != expected:
        raise ValueError(f"{paths}: seeds {seeds} do not each cover every cell")
    return rows


def calls(row: dict) -> int:
    return int(row["calls"] or row["oracle_calls"] or 0)


def saddle(row: dict) -> tuple[int, np.ndarray] | None:
    files = sorted(Path(row["out_dir"]).glob("*irc_certificate*.txt"))
    if not files:
        return None
    fields = {}
    for line in files[0].read_text().splitlines():
        key, _, rest = line.partition(" ")
        fields[key] = rest
    n = int(fields["n_atoms"])
    return n, np.array([float(v) for v in fields["saddle"].split()]).reshape(n, 3)


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean(0)
    b = b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt(((a @ rot - b) ** 2).sum() / len(a)))


def match(a: dict, b: dict, tolerance: float) -> dict:
    out = {
        "graphs": None,
        "dE": None,
        "dE_window": None,
        "rmsd": None,
        "rmsd_window": None,
        "match": False,
        "reason": "",
    }
    graphs_a = {a["forward_bonds"], a["reverse_bonds"]}
    graphs_b = {b["forward_bonds"], b["reverse_bonds"]}
    out["graphs"] = bool(a["forward_bonds"]) and graphs_a == graphs_b
    try:
        kappa = [abs(float(r["saddle_curvature"])) for r in (a, b)]
        energy = [float(r["saddle_energy"]) for r in (a, b)]
    except ValueError:
        out["reason"] = "no saddle curvature or energy"
        return out
    geometry = [saddle(r) for r in (a, b)]
    if None in geometry or not all(k > 0.0 for k in kappa):
        out["reason"] = "no certificate saddle"
        return out
    n = geometry[0][0]
    out["dE"] = abs(energy[0] - energy[1])
    out["dE_window"] = sum(n * tolerance**2 / (2.0 * k) for k in kappa)
    out["rmsd"] = kabsch_rmsd(geometry[0][1], geometry[1][1])
    out["rmsd_window"] = sum(tolerance / k for k in kappa)
    reasons = []
    if not out["graphs"]:
        reasons.append("bond graphs differ")
    if out["dE"] > out["dE_window"]:
        reasons.append("energy outside window")
    if out["rmsd"] > out["rmsd_window"]:
        reasons.append("geometry outside window")
    out["reason"] = "; ".join(reasons)
    out["match"] = not reasons
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, nargs="+", required=True)
    ap.add_argument("--candidate", type=Path, nargs="+", required=True)
    ap.add_argument("--cells", type=Path, default=HERE / "cells.txt")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    tolerance = float(OVERRIDES["--converged-force"])
    try:
        cells = read_cells(args.cells)
        base = load(args.base, cells)
        cand = load(args.candidate, cells)
    except (OSError, ValueError, KeyError) as error:
        print(error, file=sys.stderr)
        return 2
    if set(base) != set(cand):
        print("arms cover different seeds", file=sys.stderr)
        return 2
    for key in base:
        for role in ("reactant_sha256", "product_sha256"):
            if base[key][role] != cand[key][role]:
                print(
                    f"seed {key[0]} {key[1]}: arms started from different "
                    f"{role.split('_')[0]}s",
                    file=sys.stderr,
                )
                return 2
    seeds = sorted({s for s, _ in base})
    for path in [*args.base, *args.candidate]:
        print(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}")

    totals = {}
    print(
        "\nseed  base_calls cand_calls  base_search_s cand_search_s  "
        "base_unconverged cand_unconverged"
    )
    for s in seeds:
        t = {}
        for name, rows in (("base", base), ("cand", cand)):
            sub = [rows[(s, c)] for c in cells]
            t[name] = {
                "calls": sum(calls(r) for r in sub),
                "search_s": sum(float(r["search_s"] or 0.0) for r in sub),
                "unconverged": sum(r["converged"] != "yes" for r in sub),
            }
        totals[s] = t
        print(
            f"{s:>4}  {t['base']['calls']:>10} {t['cand']['calls']:>10}  "
            f"{t['base']['search_s']:>13.1f} {t['cand']['search_s']:>13.1f}  "
            f"{t['base']['unconverged']:>16} {t['cand']['unconverged']:>16}"
        )
    sum_calls = {k: sum(totals[s][k]["calls"] for s in seeds) for k in ("base", "cand")}
    sum_search = {
        k: sum(totals[s][k]["search_s"] for s in seeds) for k in ("base", "cand")
    }
    base_seed_search = [totals[s]["base"]["search_s"] for s in seeds]
    spread = max(base_seed_search) - min(base_seed_search)
    print(f"total calls base {sum_calls['base']} candidate {sum_calls['cand']}")
    print(
        f"total search base {sum_search['base']:.1f}s candidate "
        f"{sum_search['cand']:.1f}s; base per-seed spread {spread:.1f}s"
    )
    calls_ok = sum_calls["cand"] < sum_calls["base"]
    search_ok = sum_search["cand"] < sum_search["base"] - spread

    print("\ncell seed graphs dE_eV dE_window_eV rmsd_A rmsd_window_A match reason")
    matches = []
    for s in seeds:
        for c in cells:
            a, b = base[(s, c)], cand[(s, c)]
            if a["converged"] != "yes" or b["converged"] != "yes":
                continue
            m = match(a, b, tolerance)
            matches.append({"cell": c, "seed": s, **m})

            def fmt(v):
                return (
                    "na"
                    if v is None
                    else (f"{v:.4g}" if isinstance(v, float) else str(v))
                )

            print(
                c,
                s,
                fmt(m["graphs"]),
                fmt(m["dE"]),
                fmt(m["dE_window"]),
                fmt(m["rmsd"]),
                fmt(m["rmsd_window"]),
                "yes" if m["match"] else "NO",
                m["reason"],
            )
    saddles_ok = all(m["match"] for m in matches)

    print("\ncell base_connected cand_connected")
    certificates = {}
    for c in cells:
        n = {
            k: sum(rows[(s, c)]["irc"] == "connected" for s in seeds)
            for k, rows in (("base", base), ("cand", cand))
        }
        certificates[c] = n
        flag = "" if n["cand"] >= n["base"] else "  REGRESSION"
        print(f"{c} {n['base']} {n['cand']}{flag}")
    certificates_ok = all(n["cand"] >= n["base"] for n in certificates.values())

    verdict = calls_ok and search_ok and saddles_ok and certificates_ok
    print(
        f"\ncalls lower: {calls_ok}; search lower beyond spread: {search_ok}; "
        f"saddles match: {saddles_ok} ({sum(m['match'] for m in matches)}/"
        f"{len(matches)}); certificates hold: {certificates_ok}"
    )
    print("PASS" if verdict else "FAIL")
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "seeds": seeds,
                    "totals": totals,
                    "sum_calls": sum_calls,
                    "sum_search_s": sum_search,
                    "base_spread_s": spread,
                    "saddles": matches,
                    "certificates": certificates,
                    "criteria": {
                        "calls": calls_ok,
                        "search": search_ok,
                        "saddles": saddles_ok,
                        "certificates": certificates_ok,
                    },
                    "pass": verdict,
                },
                indent=1,
            )
        )
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
