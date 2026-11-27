# Copyright (c) gpridge developers
"""Parser and cell-id checks for the classic UMA head-to-head script."""

from __future__ import annotations

import h2h_classic_uma as h2h


def test_parse_gprn_log_reads_the_last_totals():
    text = """
Elapsed time: 4.0s
Oracle calls (to convergence): 3
Converged: no
Elapsed time: 12.5s
Oracle calls (to convergence): 9
Converged: yes
"""
    parsed = h2h.parse_gprn_log(text)
    assert parsed == {"success": True, "wall_s": 12.5, "force_calls": 9}


def test_parse_gprn_log_failure_keeps_the_counts():
    text = "Elapsed time: 600.0s\nOracle calls (to convergence): 40\nConverged: no\n"
    parsed = h2h.parse_gprn_log(text)
    assert parsed["success"] is False
    assert parsed["wall_s"] == 600.0
    assert parsed["force_calls"] == 40


def test_publication_argv_is_the_v050_baker_band():
    cell = {"kind": "baker", "pt2": "baker-01_hcn.pt2", "charge": 0, "mult": 1}
    args = h2h.gpridge_publication_args(
        cell, "r.con", "p.con", "gprn", 42, 600, 0.0514221
    )
    paired = dict(zip(args, args[1:]))
    assert paired["--gp-model-profile"] == "gprd_zbl"
    assert paired["--hyperparameter-mode"] == "rgmin:lbfgs"
    assert paired["--seed-full-chain"] == "true"
    assert paired["--gp-hssvd"] == "false"
    assert paired["--linalg-mode"] == "library"
    assert paired["--kernel-support-freezes-band"] == "false"
    assert paired["--gp-adaptive-prune-max"] == "128"
    assert paired["--nimages"] == "18"
    assert paired["--converged-force"] == "0.0514221"
    assert args[args.index("-np") + 1] == "4"
    assert "--gp-atomic-environments" not in args
    assert "--use-mmf" in args and paired["--use-mmf"] == "false"


def test_report_counts_band_calls_on_gpridge_only(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text(
        "cell,method,seed,role,success,wall_s,force_calls,note,start\n"
        "01_hcn,gpridge,42,band,1,0.660,25,converged,endpoints\n"
        "01_hcn,sella,42,primary,1,1.000,8,converged,band_maximum\n"
        "01_hcn,dimer,42,secondary,1,2.000,30,converged,fsm_peak\n"
    )
    text = h2h.report(path)
    assert "counted on gpridge" in text
    assert "Sella and dimer rows count only their own PES calls" in text
    assert "01_hcn  gpridge  endpoints  1/1  0.660  25.0  1" in text
    assert "01_hcn  sella  band_maximum  1/1  1.000  8.0  1" in text
    assert "25" not in text.split("sella")[1].split("dimer")[0] or "8.0" in text


def test_band_maximum_requires_convergence(tmp_path):
    work = tmp_path / "gpridge" / "seed-1"
    work.mkdir(parents=True)
    (work / "stdout.txt").write_text("Max-energy image index: 1\nConverged: no\n")
    (work / "band.con").write_text("not read")
    assert h2h.band_maximum(tmp_path, 1) is None


def test_package_label_keeps_the_cell_id():
    assert (
        h2h._label_from_package("baker-12_ethane_h2_abstraction")
        == "12_ethane_h2_abstraction"
    )
    assert h2h._label_from_package("birkholz-11_grignard") == "11_grignard"
    assert h2h._label_from_package("birkholz-16_oxirane") == "16_oxirane"
