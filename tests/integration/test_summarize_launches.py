import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SUMMARIZE_LAUNCHES = ROOT / "bench/fireworks/scripts/summarize_launches.py"


def _load_summarize_launches():
    spec = importlib.util.spec_from_file_location(
        "summarize_launches", SUMMARIZE_LAUNCHES
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_lower_converged_barrier_is_not_wrong_saddle():
    summarize = _load_summarize_launches()

    assert summarize.class_ok("20_hconh3_cation", 0.12, "yes") == "LOWER"


def test_higher_converged_barrier_is_wrong_saddle():
    summarize = _load_summarize_launches()

    assert summarize.class_ok("20_hconh3_cation", 0.60, "yes") == "WRONG"
