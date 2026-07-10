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


def test_lower_converged_barrier_is_not_wrong_saddle():
    for script in SUMMARIZE_LAUNCHES_SCRIPTS:
        summarize = _load_summarize_launches(script)

        assert summarize.class_ok("20_hconh3_cation", 0.12, "yes") == "LOWER"


def test_higher_converged_barrier_is_wrong_saddle():
    for script in SUMMARIZE_LAUNCHES_SCRIPTS:
        summarize = _load_summarize_launches(script)

        assert summarize.class_ok("20_hconh3_cation", 0.60, "yes") == "WRONG"


def test_baker_rotation_labels_have_known_barrier_classes():
    cases = [
        ("19_hnccs", 0.4525),
        ("21_acrolein_rot", 0.333),
        ("25_hcnh2", 2.657),
    ]
    for script in SUMMARIZE_LAUNCHES_SCRIPTS:
        summarize = _load_summarize_launches(script)
        for label, barrier in cases:
            assert summarize.class_ok(label, barrier, "yes") == "OK"
