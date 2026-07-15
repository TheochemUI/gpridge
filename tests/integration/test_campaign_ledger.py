import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LEDGER_SCRIPT = ROOT / "bench/fireworks/scripts/index_campaign_runs.py"


def _load_ledger_module():
    spec = importlib.util.spec_from_file_location("index_campaign_runs", LEDGER_SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ledger_preserves_completed_and_incomplete_attempts(tmp_path):
    completed = tmp_path / "b24p_exact_13_hf_abstraction"
    completed.mkdir()
    summary = {
        "pass_id": "b24p_exact",
        "label": "13_hf_abstraction",
        "conv": "TO",
        "returncode": 124,
        "argv": ["/build/gprn", "--acquisition", "tpe"],
        "algorithm_sha": "47a28289",
    }
    (completed / "summary.json").write_text(
        json.dumps(summary) + "\n", encoding="utf-8"
    )
    (completed / "summary.txt").write_text("13_hf_abstraction TO\n", encoding="utf-8")
    (completed / "run.log").write_text("[oie-pick] arm=accepted_drift\n", encoding="utf-8")

    incomplete = tmp_path / "b24q_failed_start_08_formyloxyethyl"
    incomplete.mkdir()
    (incomplete / "run.log").write_text("provider initialization failed\n", encoding="utf-8")

    ignored = tmp_path / "unrelated_01_hcn"
    ignored.mkdir()
    (ignored / "summary.json").write_text("{}\n", encoding="utf-8")

    ledger = _load_ledger_module().build_run_ledger(tmp_path, prefix="b24")

    assert ledger["schema_version"] == 1
    assert ledger["prefix"] == "b24"
    assert ledger["counts"] == {
        "attempts": 2,
        "completed_records": 1,
        "incomplete_attempts": 1,
    }
    assert [record["run_id"] for record in ledger["runs"]] == [
        "b24p_exact_13_hf_abstraction",
        "b24q_failed_start_08_formyloxyethyl",
    ]

    completed_record = ledger["runs"][0]
    assert completed_record["state"] == "recorded"
    assert completed_record["summary"] == summary
    assert completed_record["artifacts"]["summary.json"]["size"] > 0
    assert len(completed_record["artifacts"]["summary.json"]["sha256"]) == 64
    assert completed_record["artifacts"]["run.log"]["path"] == (
        "b24p_exact_13_hf_abstraction/run.log"
    )

    incomplete_record = ledger["runs"][1]
    assert incomplete_record["state"] == "incomplete"
    assert "summary" not in incomplete_record
    assert incomplete_record["artifacts"]["run.log"]["size"] > 0
