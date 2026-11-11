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


def test_package_label_keeps_the_cell_id():
    assert h2h._label_from_package("baker-12_ethane_h2_abstraction") == "12_ethane_h2_abstraction"
    assert h2h._label_from_package("birkholz-11_grignard") == "11_grignard"
    assert h2h._label_from_package("birkholz-16_oxirane") == "16_oxirane"
