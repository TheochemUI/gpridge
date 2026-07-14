import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import ModuleType

import pytest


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


def test_run_guide_argv_exposes_so3_and_acquisition_controls(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        argv = baker.run_guide_argv(
            gprn=Path("/opt/gprn"),
            reactant=Path("/data/reactant.con"),
            product=Path("/data/product.con"),
            model=Path("/models/petmad.pt"),
            metatomic_rotations=4,
            metatomic_so3_policy="always",
            acquisition="priorityCascade",
        )

        rotations_flag = argv.index("--metatomic-rotations")
        policy_flag = argv.index("--metatomic-so3-policy")
        acquisition_flag = argv.index("--acquisition")
        assert argv[rotations_flag + 1] == "4"
        assert argv[policy_flag + 1] == "always"
        assert argv[acquisition_flag + 1] == "priorityCascade"


def test_baker_task_accepts_so3_and_acquisition_controls(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        assert "metatomic_rotations" in baker.GprnBakerNebTask.optional_params
        assert "metatomic_so3_policy" in baker.GprnBakerNebTask.optional_params
        assert "acquisition" in baker.GprnBakerNebTask.optional_params
        assert (
            "fixed_point_measured_step"
            in baker.GprnBakerNebTask.optional_params
        )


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


def test_run_guide_argv_pins_rho_trust_controller(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        argv = baker.run_guide_argv(
            gprn=Path("/opt/gprn"),
            reactant=Path("/data/reactant.con"),
            product=Path("/data/product.con"),
            model=Path("/models/petmad.pt"),
        )

        rho_flag = argv.index("--rho-trust")
        assert argv[rho_flag + 1] == "true"
        assert "rho_trust" in baker.GprnBakerNebTask.optional_params


def test_run_guide_argv_exposes_model_uncertainty_independently(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        argv = baker.run_guide_argv(
            gprn=Path("/opt/gprn"),
            reactant=Path("/data/reactant.con"),
            product=Path("/data/product.con"),
            model=Path("/models/petmad.pt"),
            metatomic_so3_policy="always",
            metatomic_uncertainty=0.0,
        )

        uncertainty_flag = argv.index("--metatomic-uncertainty")
        assert argv[uncertainty_flag + 1] == "0.0"
        assert "metatomic_uncertainty" in baker.GprnBakerNebTask.optional_params


def test_run_guide_argv_exposes_deterministic_metatomic_execution(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        argv = baker.run_guide_argv(
            gprn=Path("/opt/gprn"),
            reactant=Path("/data/reactant.con"),
            product=Path("/data/product.con"),
            model=Path("/models/petmad.pt"),
            metatomic_deterministic=True,
        )

        deterministic_flag = argv.index("--metatomic-deterministic")
        assert argv[deterministic_flag + 1] == "true"
        assert "metatomic_deterministic" in baker.GprnBakerNebTask.optional_params


def test_run_guide_argv_exposes_independent_reparameterization_controls(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        argv = baker.run_guide_argv(
            gprn=Path("/opt/gprn"),
            reactant=Path("/data/reactant.con"),
            product=Path("/data/product.con"),
            model=Path("/models/petmad.pt"),
            fixed_point_measured_step=False,
            fixed_point_reparam=False,
            hook_reparam=True,
        )

        measured_flag = argv.index("--oie-fixed-point-measured-step")
        fixed_flag = argv.index("--oie-fixed-point-reparam")
        hook_flag = argv.index("--oie-hook-reparam")
        assert argv[measured_flag + 1] == "false"
        assert argv[fixed_flag + 1] == "false"
        assert argv[hook_flag + 1] == "true"


def test_run_guide_argv_exposes_mmf_seed_displacement(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        argv = baker.run_guide_argv(
            gprn=Path("/opt/gprn"),
            reactant=Path("/data/reactant.con"),
            product=Path("/data/product.con"),
            model=Path("/models/petmad.pt"),
            mmf_perturb=0.0,
        )

        perturb_flag = argv.index("--mmf-perturb")
        assert argv[perturb_flag + 1] == "0.0"
        assert "mmf_perturb" in baker.GprnBakerNebTask.optional_params


def test_select_baker_labels_validates_focused_campaign(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        assert baker.select_baker_labels(None) == baker.BAKER_LABELS
        assert baker.select_baker_labels(["02_hcch", "03_h2co"]) == [
            "02_hcch",
            "03_h2co",
        ]
        with pytest.raises(ValueError):
            baker.select_baker_labels(["not_a_baker_system"])


def test_collect_run_provenance_identifies_source_and_binary(monkeypatch, tmp_path):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)
        root = tmp_path / script.parent.name
        rgpot = root / "subprojects/rgpot"
        rgpot.mkdir(parents=True)
        gprn = root / "build/gprn"
        gprn.parent.mkdir(parents=True)
        gprn.write_bytes(b"gprn-test-binary")
        core_library = gprn.parent / "libgpr_optim.so"
        core_library.write_bytes(b"gpr-optim-test-library")

        def fake_revision(repo, paths=()):
            if Path(repo) == rgpot:
                return "rgpot-sha"
            if paths:
                assert ":(exclude,top)gpr/neb/baker_firetasks.py" in paths
                assert ":(exclude,top)gpr/neb/summarize_launches.py" in paths
            return "algorithm-sha" if paths else "source-sha"

        monkeypatch.setattr(baker, "_git_revision", fake_revision)
        monkeypatch.setattr(baker, "_tracked_tree_clean", lambda _: True)

        provenance = baker.collect_run_provenance(root, gprn)

        assert provenance["source_sha"] == "source-sha"
        assert provenance["algorithm_sha"] == "algorithm-sha"
        assert provenance["rgpot_sha"] == "rgpot-sha"
        assert provenance["source_tracked_clean"] is True
        assert provenance["gprn_sha256"] == hashlib.sha256(
            b"gprn-test-binary"
        ).hexdigest()
        assert provenance["gprn_size"] == len(b"gprn-test-binary")
        assert provenance["gprn_mtime_ns"] == gprn.stat().st_mtime_ns
        assert provenance["runtime_artifacts"]["libgpr_optim.so"][
            "sha256"
        ] == hashlib.sha256(b"gpr-optim-test-library").hexdigest()
        assert provenance["runtime_manifest_sha256"] == hashlib.sha256(
            json.dumps(
                provenance["runtime_artifacts"],
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()


def test_validate_run_id_accepts_unique_slug_and_rejects_path_escape(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)
        assert baker.validate_run_id("head709c_np1_120") == "head709c_np1_120"
        with pytest.raises(ValueError):
            baker.validate_run_id("../pass1")
