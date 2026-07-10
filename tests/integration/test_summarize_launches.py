import importlib.util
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
    spec.loader.exec_module(module)
    return module


def test_lower_converged_barrier_is_not_wrong_saddle():
    for script in SUMMARIZE_LAUNCHES_SCRIPTS:
        summarize = _load_summarize_launches(script)

        assert summarize.class_ok("20_hconh3_cation", 0.12, "yes") == "LOWER"


def test_higher_converged_barrier_is_wrong_saddle():
    for script in SUMMARIZE_LAUNCHES_SCRIPTS:
        summarize = _load_summarize_launches(script)

        assert summarize.class_ok("20_hconh3_cation", 0.60, "yes") == "WRONG"
