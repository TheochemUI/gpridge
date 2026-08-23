#!/usr/bin/env python3
"""Self-check for fsm_guess.py. Run: python3 test_fsm_guess.py

Fixtures are trimmed copies of real campaign output, so a change in the
log format that breaks the parse fails here rather than silently
producing an empty table.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fsm_guess import (  # noqa: E402
    build_rows,
    calls_to_force,
    guess_force,
    summarize,
)

DIMER_OPT = """\
MinModeTranslate: STEP      TIME          ENERGY    MAX-FORCE     STEPSIZE    CURVATURE  ROT-STEPS
MinModeTranslate:    0  20:52:30    -2540.376493       1.0079     --------    -0.554308          1
MinModeTranslate:    0  20:52:30    -2540.376493       1.0079     0.022984    -0.554308          1
MinModeTranslate:    1  20:52:30    -2540.389398       1.0987     --------    -3.956305          1
"""

# Force falls below 1.0079 at the third traced iteration, where the
# oracle count reads 60. The last line is below it too, and must not
# overwrite the first crossing.
GPRN_OUT = """\
[gp_oie] outer=1 ci_true_Fmax=3.10 oracle_calls=20 exit=ei
[gp_oie] outer=2 ci_true_Fmax=1.50 oracle_calls=40 exit=ei
[gp_oie] outer=3 ci_true_Fmax=0.90 oracle_calls=60 exit=ei
[gp_oie] outer=4 ci_true_Fmax=0.20 oracle_calls=80 exit=ei
Oracle calls (to convergence): 106  (endpoints=2, initial=0, outer=101)
Converged: yes  (dimer-refined)
"""

SUMMARY = {
    "forward_barrier_eV": 2.0,
    "reverse_barrier_eV": 1.5,
    "spin": 1,
    "fsm_wrapper_calls": 84,
    "ts_wrapper_calls": 51,
    "total_wrapper_calls": 137,
    "ts_converged": True,
    "ts_fmax_eV_A": 0.01439,
    "fmax_tol_eV_A": 0.0514221,
}


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fsm = root / "fsm" / "01_hcn"
        gp = root / "gp" / "01_hcn"
        fsm.mkdir(parents=True)
        gp.mkdir(parents=True)
        (fsm / "dimer_opt.log").write_text(DIMER_OPT)
        (fsm / "summary.json").write_text(json.dumps(SUMMARY))
        (gp / "gprn.out").write_text(GPRN_OUT)

        assert guess_force(fsm / "dimer_opt.log") == 1.0079, "step-0 force"

        got = calls_to_force(gp / "gprn.out", 1.0079)
        assert got["reached_guess_at"] == 60, got
        assert got["converged_calls"] == 106, got
        assert got["gp_converged"] is True, got

        # A target below every traced force is never reached, and that
        # must read as None rather than as the last count.
        assert calls_to_force(gp / "gprn.out", 1e-6)["reached_guess_at"] is None

        rows = build_rows(root / "fsm", root / "gp")
        assert len(rows) == 1, rows
        r = rows[0]
        assert r["label"] == "01_hcn"
        assert r["fsm_calls"] == 84 and r["total_calls"] == 137
        assert r["reached_guess_at"] == 60

        s = summarize(rows)
        assert s["n_paired_to_guess"] == 1
        assert s["to_guess_gp_cheaper_on"] == 1, s
        assert s["fsm_total_mean"] == 137, s

        # A cell with no GP trace still reports its FSM cost.
        (root / "fsm" / "02_none").mkdir()
        (root / "fsm" / "02_none" / "dimer_opt.log").write_text(DIMER_OPT)
        (root / "fsm" / "02_none" / "summary.json").write_text(json.dumps(SUMMARY))
        rows2 = build_rows(root / "fsm", root / "gp")
        assert len(rows2) == 2
        s2 = summarize(rows2)
        assert s2["n_paired_to_guess"] == 1
        # The FSM total counts every FSM-converged cell, including the
        # one with no GP trace. A GP convergence flag that overwrote the
        # FSM one would drop that cell and report a total over the wrong
        # predicate, or none at all.
        assert s2["fsm_total_mean"] == 137, s2
        assert rows2[1]["fsm_converged"] is True and rows2[1]["gp_converged"] is False

        # A run that converged on force but landed below an endpoint is
        # not a located transition state; its cost must stay out of the
        # average of what finding one costs.
        bad = dict(SUMMARY, forward_barrier_eV=-1.4, total_wrapper_calls=1142)
        (root / "fsm" / "03_bad").mkdir()
        (root / "fsm" / "03_bad" / "dimer_opt.log").write_text(DIMER_OPT)
        (root / "fsm" / "03_bad" / "summary.json").write_text(json.dumps(bad))
        rows3 = build_rows(root / "fsm", root / "gp")
        s3 = summarize(rows3)
        assert len(rows3) == 3, rows3
        assert s3["fsm_total_mean"] == round((137 + 137 + 1142) / 3, 1), s3
        assert s3["n_valid_barrier"] == 2, s3
        assert s3["fsm_total_valid_mean"] == 137, s3
        bad_row = [r for r in rows3 if r["label"] == "03_bad"][0]
        assert bad_row["valid_barrier"] is False and bad_row["fsm_converged"] is True

    print("fsm_guess self-check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
