import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SUMMARIZE_LAUNCHES_SCRIPTS = [
    ROOT / "bench/fireworks/scripts/summarize_launches.py",
    ROOT / "gpr/neb/summarize_launches.py",
]


def _load_summarize_launches(path: Path):
    spec = importlib.util.spec_from_file_location(
        f"summarize_launches_{path.parent.name}", path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    previous_baker_firetasks = sys.modules.pop("baker_firetasks", None)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
        if previous_baker_firetasks is not None:
            sys.modules["baker_firetasks"] = previous_baker_firetasks
        else:
            sys.modules.pop("baker_firetasks", None)
    return module


def test_petmad_barriers_are_loaded_from_baker_baseline():
    for script in SUMMARIZE_LAUNCHES_SCRIPTS:
        summarize = _load_summarize_launches(script)

        references = summarize.load_petmad_barrier_references()

        assert len(references) == 24
        assert references["01_hcn"] == {
            "cineb": 2.918234,
            "mmf": 2.918243,
        }
        assert references["05_cyclopropyl"] == {
            "cineb": 0.319912,
            "mmf": 0.320004,
        }
        assert references["09_parentdielsalder"] == {
            "cineb": 0.471939,
            "mmf": 0.471092,
        }


def test_lower_converged_barrier_fails_reference_interval():
    for script in SUMMARIZE_LAUNCHES_SCRIPTS:
        summarize = _load_summarize_launches(script)

        assert summarize.class_ok("20_hconh3_cation", 0.12, "yes") == "LOWER"
        assert summarize.class_ok("01_hcn", 2.16665, "yes") == "LOWER"
        assert summarize.class_ok("05_cyclopropyl", 0.0288992, "yes") == "LOWER"


def test_higher_converged_barrier_is_wrong_saddle():
    for script in SUMMARIZE_LAUNCHES_SCRIPTS:
        summarize = _load_summarize_launches(script)

        assert summarize.class_ok("20_hconh3_cation", 0.60, "yes") == "HIGHER"


def test_baker_rotation_labels_have_known_barrier_classes():
    cases = [
        ("19_hnccs", 0.4525),
        ("21_acrolein_rot", 0.2477),
        ("25_hcnh2", 2.3475),
    ]
    for script in SUMMARIZE_LAUNCHES_SCRIPTS:
        summarize = _load_summarize_launches(script)
        for label, barrier in cases:
            assert summarize.class_ok(label, barrier, "yes") == "OK"


def test_nonreference_rotation_barriers_are_not_accepted():
    cases = [
        ("21_acrolein_rot", 0.333, "HIGHER"),
        ("25_hcnh2", 2.657, "HIGHER"),
    ]
    for script in SUMMARIZE_LAUNCHES_SCRIPTS:
        summarize = _load_summarize_launches(script)
        for label, barrier, expected in cases:
            assert summarize.class_ok(label, barrier, "yes") == expected


def test_acceptance_references_include_csv_time_and_marks_gomes_calls():
    for script in SUMMARIZE_LAUNCHES_SCRIPTS:
        summarize = _load_summarize_launches(script)

        references = summarize.load_baker_acceptance_references()

        assert len(references) == 24
        assert references["01_hcn"] == {
            "barrier_cineb": 2.918234,
            "barrier_mmf": 2.918243,
            "time_target": 5.66434,
            "calls_target": 26,
        }
        assert references["03_h2co"]["time_target"] == 8.81704
        assert references["03_h2co"]["calls_target"] == 55


def test_result_must_beat_barrier_time_and_call_targets():
    for script in SUMMARIZE_LAUNCHES_SCRIPTS:
        summarize = _load_summarize_launches(script)
        references = summarize.load_baker_acceptance_references()

        score = summarize.score_result(
            "01_hcn",
            bar=2.918240,
            conv="yes",
            oracle=25,
            wall=5.0,
            references=references,
        )

        assert score["barrier_class"] == "OK"
        assert score["barrier_error"] == 0.0
        assert score["time_target"] == 5.66434
        assert score["time_delta"] == 5.0 - 5.66434
        assert score["time_ok"] is True
        assert score["calls_target"] == 26
        assert score["calls_delta"] == -1
        assert score["calls_ok"] is True
        assert score["accepted"] is True


def test_result_does_not_pass_by_tying_or_missing_any_target():
    for script in SUMMARIZE_LAUNCHES_SCRIPTS:
        summarize = _load_summarize_launches(script)
        references = summarize.load_baker_acceptance_references()

        time_tie = summarize.score_result(
            "01_hcn",
            bar=2.918240,
            conv="yes",
            oracle=25,
            wall=5.66434,
            references=references,
        )
        calls_tie = summarize.score_result(
            "01_hcn",
            bar=2.918240,
            conv="yes",
            oracle=26,
            wall=5.0,
            references=references,
        )
        wrong_barrier = summarize.score_result(
            "01_hcn",
            bar=2.93986,
            conv="yes",
            oracle=18,
            wall=2.0,
            references=references,
        )
        unconverged = summarize.score_result(
            "01_hcn",
            bar=None,
            conv="no",
            oracle=None,
            wall=1.0,
            references=references,
        )

        assert time_tie["time_ok"] is False
        assert time_tie["accepted"] is False
        assert calls_tie["calls_ok"] is False
        assert calls_tie["accepted"] is False
        assert wrong_barrier["barrier_class"] == "HIGHER"
        assert wrong_barrier["accepted"] is False
        assert unconverged["accepted"] is False
