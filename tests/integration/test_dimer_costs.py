import copy
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "dimer_costs", ROOT / "bench/terra/summarize_dimer_costs.py"
)
COSTS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COSTS)


def record():
    return {
        "case": {"set": "birkholz", "label": "11_grignard"},
        "method": "gprd",
        "status": "finished",
        "band": {"calls": 108, "calls_complete": True, "wall_s": 625.0},
        "dimer": {
            "calls": 40,
            "calls_complete": True,
            "wall_s": 35.0,
            "validation_wall_s": 5.0,
            "converged": True,
            "returncode": 0,
        },
        "search_calls": 148,
        "pipeline_wall_s": 660.0,
        "validation_calls": 223,
    }


def test_band_cost_does_not_change_dimer_cost():
    first = record()
    second = copy.deepcopy(first)
    second["band"].update(calls=5000, wall_s=9000.0)
    second.update(search_calls=5040, pipeline_wall_s=9035.0)
    a, b = (COSTS.summarize_record(raw) for raw in (first, second))
    assert (
        a["dimer"]
        == b["dimer"]
        == {
            "calls": 40,
            "calls_lower_bound": False,
            "search_wall_s": 30.0,
            "validation_wall_s": 5.0,
        }
    )
    assert a["band_preparation"]["calls"] == 108
    assert b["band_preparation"]["calls"] == 5000
    assert a["pipeline_search_calls"] == 148
    assert b["pipeline_search_calls"] == 5040


def test_force_hit_and_timeout_remain_distinct():
    raw = record()
    raw["dimer"].update(
        calls=125, calls_complete=False, converged=False, returncode=124
    )
    force = {
        "label": "11_grignard",
        "force_converged": True,
        "saddle_certified": False,
        "first_force_hit": {"dimer_calls": 22, "search_calls": 130},
        "force_hit_wall_upper_bound_s": 835.0,
    }
    row = COSTS.summarize_record(raw, force)
    assert row["force_converged"] is True
    assert row["force_dimer_calls_upper_bound"] == 22
    assert row["force_dimer_wall_upper_bound_s"] == 210.0
    assert row["dimer_converged"] is False
    assert row["saddle_certified"] is False
    assert row["dimer"]["calls_lower_bound"] is True


def test_terminal_force_prefix_requires_known_band_count():
    raw = record()
    force = {
        "label": "11_grignard",
        "force_converged": True,
        "saddle_certified": True,
        "first_force_hit": {"search_calls": 148},
    }
    assert COSTS.summarize_record(raw, force)["force_dimer_calls_upper_bound"] == 40
    raw["band"]["calls_complete"] = False
    assert COSTS.summarize_record(raw, force)["force_dimer_calls_upper_bound"] is None


def test_missing_case_remains_in_denominator(tmp_path):
    (tmp_path / "campaign.json").write_text(
        json.dumps({"cells": [{"set": "birkholz", "label": "11_grignard"}]})
    )
    (tmp_path / "launch-1.json").write_text(
        json.dumps({"set": "birkholz", "labels": ["11_grignard"]})
    )
    report = COSTS.summarize(tmp_path)
    assert report["requested_cases"] == 1
    assert report["finished_cases"] == 0
    assert report["force_scored_cases"] == 0
    assert report["cases"][0]["dimer"]["calls"] is None


def test_force_report_cannot_be_attached_to_a_different_run(tmp_path):
    (tmp_path / "campaign.json").write_text(
        json.dumps({"cells": [{"set": "birkholz", "label": "11_grignard"}]})
    )
    (tmp_path / "launch-1.json").write_text(
        json.dumps({"set": "birkholz", "labels": ["11_grignard"]})
    )
    cell = tmp_path / "birkholz/11_grignard"
    cell.mkdir(parents=True)
    (cell / "result.json").write_text(json.dumps(record()))
    force = {"cases": [{"label": "11_grignard", "result": {"sha256": "wrong"}}]}
    with pytest.raises(ValueError, match="different result bytes"):
        COSTS.summarize(tmp_path, force)


def test_invalid_timing_is_not_clamped_to_zero():
    raw = record()
    raw["dimer"]["validation_wall_s"] = 36.0
    with pytest.raises(ValueError, match="exceeds"):
        COSTS.summarize_record(raw)
