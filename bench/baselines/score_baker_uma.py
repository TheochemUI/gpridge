#!/usr/bin/env python3
"""Score a UMA Baker-24 GP board against the UMA FSM-RIC+dimer baseline.

Same-PES comparison: both arms run uma-s-1p1 omol, so the reference
barrier is the FSM baseline's dimer-refined saddle and the budgets are
its wrapper-call total and wall time. A row passes when the GP run
converged, used fewer oracle calls than the baseline total, and
finished faster than the baseline's FSM+dimer wall. Barrier deviation
is reported for channel inspection; a deviation above the campaign
force tolerance (eV/A) times one angstrom is flagged, not failed,
since the channel verdict needs the saddle geometry, not one number.

Usage: score_baker_uma.py <gp_board_root> <fsm_baseline_root>
Cell dirs: <gp_board_root>/<label>/gprn.out,
           <fsm_baseline_root>/<label>/summary.json
"""

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

FMAX_TOL = 0.0514221


def _iostream_float() -> str:
    path = Path(__file__).resolve().parents[2] / "tools" / "iostream_float.py"
    spec = importlib.util.spec_from_file_location("iostream_float", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.IOSTREAM_FLOAT


IOSTREAM_FLOAT = _iostream_float()


def main() -> int:
    root = Path(sys.argv[1]).expanduser()
    base = Path(sys.argv[2]).expanduser()
    labels = sorted(p.name for p in base.iterdir() if (p / "summary.json").is_file())
    n_pass = 0
    rows = []
    for label in labels:
        ref = json.loads((base / label / "summary.json").read_text())
        ref_calls = int(ref["total_wrapper_calls"])
        ref_bar = float(ref["forward_barrier_eV"])
        ref_wall = float(ref.get("fsm_secs", 0.0)) + float(ref.get("ts_secs", 0.0))
        log = root / label / "gprn.out"
        if not log.is_file():
            rows.append(f"{label:28s} MISSING")
            continue
        text = log.read_text(errors="replace")
        conv = "Converged: yes" in text
        m = re.search(
            rf"Barrier energy \(eV\):\s*({IOSTREAM_FLOAT})",
            text,
        )
        if m is None:
            bar = float("nan")
            undefined_barrier = False
        else:
            bar = float(m.group(1))
            undefined_barrier = not math.isfinite(bar)
        m = re.search(r"Oracle calls[^:]*: (\d+)", text)
        calls = int(m.group(1)) if m else -1
        m = re.search(r"Elapsed time: ([0-9.]+)", text)
        wall = float(m.group(1)) if m else float("nan")
        dbar = bar - ref_bar
        calls_ok = conv and 0 < calls < ref_calls
        wall_ok = conv and (ref_wall <= 0.0 or wall < ref_wall)
        channel_flag = undefined_barrier or (
            math.isfinite(dbar) and abs(dbar) > FMAX_TOL
        )
        ok = conv and calls_ok and wall_ok
        n_pass += ok
        wall_ref_txt = f"{ref_wall:.0f}" if ref_wall > 0 else "NA"
        rows.append(
            f"{label:28s} conv={'yes' if conv else 'NO'} bar={bar:.4f} "
            f"ref={ref_bar:.4f} dbar={dbar:+.4f}{' CHANNEL?' if channel_flag else ''} "
            f"calls={calls}/{ref_calls} wall={wall:.0f}/{wall_ref_txt}s "
            f"accepted={'YES' if ok else 'no'}"
        )
    print("\n".join(rows))
    print(f"TOTAL {n_pass}/{len(labels)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
