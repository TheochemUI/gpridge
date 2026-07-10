import importlib.util
import sys
import types
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[2]
BAKER_FIRETASKS_SCRIPTS = [
    ROOT / "bench/fireworks/scripts/baker_firetasks.py",
    ROOT / "gpr/neb/baker_firetasks.py",
]


def _install_fireworks_stub(monkeypatch) -> None:
    fireworks = types.ModuleType("fireworks")

    class FiretaskBase(dict):
        pass

    class FWAction:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def explicit_serialize(cls):
        return cls

    fireworks.FiretaskBase = FiretaskBase
    fireworks.FWAction = FWAction
    fireworks.explicit_serialize = explicit_serialize
    monkeypatch.setitem(sys.modules, "fireworks", fireworks)


def _load_baker_firetasks(monkeypatch, path: Path) -> ModuleType:
    _install_fireworks_stub(monkeypatch)
    spec = importlib.util.spec_from_file_location(
        f"baker_firetasks_{path.parent.name}", path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_guide_argv_uses_tpe_acquisition_for_baker_campaign(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        argv = baker.run_guide_argv(
            gprn=Path("/opt/gprn"),
            reactant=Path("/data/reactant.con"),
            product=Path("/data/product.con"),
            model=Path("/models/petmad.pt"),
        )

        acquisition_flag = argv.index("--acquisition")
        assert argv[acquisition_flag + 1] == "tpe"
        assert "priorityCascade" not in argv


def test_run_guide_argv_enables_adaptive_so3_for_baker_campaign(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        argv = baker.run_guide_argv(
            gprn=Path("/opt/gprn"),
            reactant=Path("/data/reactant.con"),
            product=Path("/data/product.con"),
            model=Path("/models/petmad.pt"),
        )

        rotations_flag = argv.index("--metatomic-rotations")
        policy_flag = argv.index("--metatomic-so3-policy")
        assert argv[rotations_flag + 1] == "8"
        assert argv[policy_flag + 1] == "adaptive"


def test_run_guide_argv_pins_inner_uncertainty_halt(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        argv = baker.run_guide_argv(
            gprn=Path("/opt/gprn"),
            reactant=Path("/data/reactant.con"),
            product=Path("/data/product.con"),
            model=Path("/models/petmad.pt"),
        )

        inner_unc_flag = argv.index("--inner-unc-relative")
        assert argv[inner_unc_flag + 1] == "0.5"
