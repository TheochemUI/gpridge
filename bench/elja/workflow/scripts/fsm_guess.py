#!/usr/bin/env python3
"""Cost to the FSM guess, for FSM-RIC and for the GP-NEB loop.

The freezing string method returns an approximation to the saddle, not a
converged saddle. Its published per-system totals therefore price a
different product than an oracle-call count taken to a force tolerance,
and the two are not comparable as printed. This module builds the
comparison that is:

1. ``guess`` reads the force at the geometry FSM hands to the refiner.
   That is step 0 of the minimum-mode translation log, before any
   refinement step has been taken, so it is the quality of the guess
   itself.
2. ``calls`` walks a GP-NEB trace and reports the oracle-call count at
   the first outer iteration whose true climbing-image force is at or
   below that same value. Both numbers then price the same product.
3. ``table`` joins the two per label and reports the converged totals
   alongside, all measured on the same potential at the same tolerance.

The FSM total is always the measured wrapper count from the run on this
potential, never a published figure, because the published figure counts
something else.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

# "MinModeTranslate:  0  20:52:30  -2540.376493  1.0079  ..." -- step,
# time, energy, max force. Step 0 is the FSM guess before refinement.
_STEP0 = re.compile(
    r"^MinModeTranslate:\s+0\s+\S+\s+(-?[\d.]+(?:[eE][+-]?\d+)?)"
    r"\s+([\d.]+(?:[eE][+-]?\d+)?)"
)
_CI_FORCE = re.compile(r"ci_true_Fmax=([\d.eE+-]+)")
_ORACLE = re.compile(r"oracle_calls=(\d+)")
_CONVERGED_CALLS = re.compile(r"Oracle calls \(to convergence\):\s*(\d+)")
_CONVERGED = re.compile(r"Converged:\s*(\w+)")


def guess_force(dimer_opt_log: Path) -> float | None:
    """Max force at the geometry FSM hands over, in eV/A."""
    for line in dimer_opt_log.read_text(errors="ignore").splitlines():
        m = _STEP0.match(line)
        if m:
            return float(m.group(2))
    return None


def fsm_costs(summary_json: Path) -> dict:
    """Measured wrapper call counts for one FSM-RIC run."""
    d = json.loads(summary_json.read_text())
    fwd = d.get("forward_barrier_eV")
    rev = d.get("reverse_barrier_eV")
    # A run can converge on force and still land below an endpoint. A
    # negative barrier says the located point is not the transition
    # state for this reaction, so its call count prices nothing and must
    # not enter an average of the cost of finding one.
    valid = (
        fwd is not None and rev is not None and float(fwd) > 0.0 and float(rev) > 0.0
    )
    return {
        "spin": d.get("spin"),
        "forward_barrier_eV": fwd,
        "reverse_barrier_eV": rev,
        "valid_barrier": bool(valid),
        "fsm_calls": int(d["fsm_wrapper_calls"]),
        "ts_calls": int(d["ts_wrapper_calls"]),
        "total_calls": int(d["total_wrapper_calls"]),
        "fsm_converged": bool(d.get("ts_converged")),
        "final_fmax": float(d.get("ts_fmax_eV_A", float("nan"))),
        "tolerance": float(d.get("fmax_tol_eV_A", float("nan"))),
    }


def calls_to_force(trace: Path, target_force: float) -> dict:
    """Oracle calls for a GP-NEB trace to first reach ``target_force``.

    ``reached`` is None when the run never got there, which is a result
    and not a gap: it says the loop stopped above the guess quality.
    """
    reached = None
    last_calls = None
    text = trace.read_text(errors="ignore")
    for line in text.splitlines():
        if not line.startswith("[gp_oie]"):
            continue
        mf, mo = _CI_FORCE.search(line), _ORACLE.search(line)
        if not (mf and mo):
            continue
        try:
            force = float(mf.group(1))
        except ValueError:
            continue
        last_calls = int(mo.group(1))
        if reached is None and force <= target_force:
            reached = last_calls
    conv = _CONVERGED.search(text)
    calls = _CONVERGED_CALLS.search(text)
    return {
        "reached_guess_at": reached,
        "calls_seen": last_calls,
        "converged_calls": int(calls.group(1)) if calls else None,
        "gp_converged": (conv.group(1) == "yes") if conv else False,
    }


def build_rows(fsm_root: Path, gp_root: Path) -> list[dict]:
    rows = []
    for cell in sorted(p for p in fsm_root.iterdir() if p.is_dir()):
        summary, dlog = cell / "summary.json", cell / "dimer_opt.log"
        if not (summary.exists() and dlog.exists()):
            continue
        gf = guess_force(dlog)
        if gf is None:
            continue
        row = {"label": cell.name, "guess_fmax_eV_A": gf}
        row.update(fsm_costs(summary))
        trace = gp_root / cell.name / "gprn.out"
        if trace.exists():
            row.update(calls_to_force(trace, gf))
        else:
            row.update(
                {
                    "reached_guess_at": None,
                    "calls_seen": None,
                    "converged_calls": None,
                    "gp_converged": False,
                }
            )
        rows.append(row)
    return rows


FIELDS = [
    "label",
    "guess_fmax_eV_A",
    "fsm_calls",
    "reached_guess_at",
    "ts_calls",
    "total_calls",
    "converged_calls",
    "fsm_converged",
    "valid_barrier",
    "forward_barrier_eV",
    "reverse_barrier_eV",
    "spin",
    "gp_converged",
    "final_fmax",
    "tolerance",
]


def write_csv(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def summarize(rows: list[dict]) -> dict:
    """Aggregates over the cells that carry each number.

    Cost to the guess averages only cells where both methods reached it,
    so the pair is drawn from the same systems.
    """
    paired = [r for r in rows if r.get("reached_guess_at") is not None]
    fsm_tot = [r["total_calls"] for r in rows if r["fsm_converged"]]
    fsm_ok = [
        r["total_calls"] for r in rows if r["fsm_converged"] and r["valid_barrier"]
    ]
    fsm_str = [r["fsm_calls"] for r in rows]
    gp_conv = [
        r["converged_calls"]
        for r in rows
        if r.get("gp_converged") and r.get("converged_calls")
    ]
    out = {
        "n_cells": len(rows),
        "n_paired_to_guess": len(paired),
        "fsm_string_mean": round(st.mean(fsm_str), 1) if fsm_str else None,
        "fsm_total_mean": round(st.mean(fsm_tot), 1) if fsm_tot else None,
        "fsm_total_median": round(st.median(fsm_tot), 1) if fsm_tot else None,
        "n_valid_barrier": len(fsm_ok),
        "fsm_total_valid_mean": round(st.mean(fsm_ok), 1) if fsm_ok else None,
        "fsm_total_valid_median": round(st.median(fsm_ok), 1) if fsm_ok else None,
        "gp_converged_mean": round(st.mean(gp_conv), 1) if gp_conv else None,
    }
    if paired:
        f = [r["fsm_calls"] for r in paired]
        g = [r["reached_guess_at"] for r in paired]
        out["to_guess_fsm_mean"] = round(st.mean(f), 1)
        out["to_guess_gp_mean"] = round(st.mean(g), 1)
        out["to_guess_gp_cheaper_on"] = sum(1 for a, b in zip(g, f) if a < b)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fsm-root", type=Path, required=True)
    ap.add_argument("--gp-root", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)
    rows = build_rows(args.fsm_root, args.gp_root)
    if not rows:
        print("no FSM cells found", file=sys.stderr)
        return 1
    write_csv(rows, args.out_csv)
    summary = summarize(rows)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
