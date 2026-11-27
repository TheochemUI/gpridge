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


def test_run_guide_argv_uses_the_production_acquisition_for_baker_campaign(
    monkeypatch,
):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        argv = baker.run_guide_argv(
            gprn=Path("/opt/gprn"),
            reactant=Path("/data/reactant.con"),
            product=Path("/data/product.con"),
            model=Path("/models/petmad.pt"),
        )

        acquisition_flag = argv.index("--acquisition")
        # The production stack (175407044) acquires by maximum variance.
        assert argv[acquisition_flag + 1] == "max_variance"
        assert "priorityCascade" not in argv


def test_run_guide_argv_matches_petmad_baker_reference_settings(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        argv = baker.run_guide_argv(
            gprn=Path("/opt/gprn"),
            reactant=Path("/data/reactant.con"),
            product=Path("/data/product.con"),
            model=Path("/models/pet-mad-v1.1.0.pt"),
        )

        assert argv[argv.index("--nimages") + 1] == "8"
        assert argv[argv.index("--converged-force") + 1] == "0.05"
        assert argv[argv.index("--metatomic-rotations") + 1] == "1"
        assert argv[argv.index("--metatomic-so3-policy") + 1] == "raw"
        assert argv[argv.index("--metatomic-deterministic") + 1] == "true"
        assert argv[argv.index("--oie-fixed-point-reparam") + 1] == "false"
        assert argv[argv.index("--oie-hook-reparam") + 1] == "false"


def test_run_guide_argv_records_baker_geometry_trace(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        argv = baker.run_guide_argv(
            gprn=Path("/opt/gprn"),
            reactant=Path("/data/reactant.con"),
            product=Path("/data/product.con"),
            model=Path("/models/pet-mad-v1.1.0.pt"),
            max_wall_seconds=120,
        )

        assert argv[argv.index("--trace-band-history") + 1] == "true"
        assert argv[argv.index("--trace-con") + 1] == "band_trace.con"
        assert argv[argv.index("--write-con") + 1] == "final_band.con"
        assert argv[argv.index("--output") + 1] == "band_trace.h5"
        assert argv[argv.index("--max-wall-seconds") + 1] == "120"


def test_parse_gprn_log_recovers_last_outer_state_after_timeout(monkeypatch):
    text = "\n".join(
        [
            "[gp_oie] outer=7 inner=0 bar=1.25 oracle_calls=18 dt=0.5",
            "[gp_oie] outer=8 inner=0 bar=0.75 oracle_calls=21 dt=0.6",
        ]
    )
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        parsed = baker.parse_gprn_log(text)

        assert parsed == {"conv": "TO", "bar": 0.75, "oracle": 21}


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        ("2", 2.0),
        ("0", 0.0),
        ("9e-05", 9e-05),
        ("1e-05", 1e-05),
        ("-0.5", -0.5),
    ],
)
def test_parse_gprn_log_reads_iostream_barrier_spellings(
    monkeypatch, printed, expected
):
    text = (
        f"Barrier energy (eV): {printed}  (forward: E_saddle - E_reactant)\n"
        "Converged: yes\n"
    )
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        parsed = baker.parse_gprn_log(text)

        assert parsed["conv"] == "yes"
        assert parsed["bar"] == pytest.approx(expected)


def test_parse_gprn_log_nan_summary_does_not_keep_an_earlier_bar(monkeypatch):
    text = "\n".join(
        [
            "[gp_oie] outer=7 inner=0 bar=1.25 oracle_calls=18 dt=0.5",
            "[gp_oie] outer=8 inner=0 bar=0.75 oracle_calls=21 dt=0.6",
            "Barrier energy (eV): nan  (forward: E_saddle - E_reactant)",
            "Converged: yes",
        ]
    )
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        parsed = baker.parse_gprn_log(text)

        assert parsed["conv"] == "yes"
        assert parsed["bar"] is None
        assert parsed["oracle"] == 21


def test_run_guide_argv_keeps_so3_averaging_opt_in(monkeypatch):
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
        assert argv[rotations_flag + 1] == "1"
        assert argv[policy_flag + 1] == "raw"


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
        assert "fixed_point_measured_step" in baker.GprnBakerNebTask.optional_params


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
                assert "gpr" in paths
                assert not any(str(p).startswith(":(exclude") for p in paths)
            return "algorithm-sha" if paths else "source-sha"

        monkeypatch.setattr(baker, "_git_revision", fake_revision)
        monkeypatch.setattr(baker, "_tracked_tree_clean", lambda _: True)

        provenance = baker.collect_run_provenance(root, gprn)

        assert provenance["source_sha"] == "source-sha"
        assert provenance["algorithm_sha"] == "algorithm-sha"
        assert provenance["rgpot_sha"] == "rgpot-sha"
        assert provenance["source_tracked_clean"] is True
        assert (
            provenance["gprn_sha256"] == hashlib.sha256(b"gprn-test-binary").hexdigest()
        )
        assert provenance["gprn_size"] == len(b"gprn-test-binary")
        assert provenance["gprn_mtime_ns"] == gprn.stat().st_mtime_ns
        assert (
            provenance["runtime_artifacts"]["libgpr_optim.so"]["sha256"]
            == hashlib.sha256(b"gpr-optim-test-library").hexdigest()
        )
        assert (
            provenance["runtime_manifest_sha256"]
            == hashlib.sha256(
                json.dumps(
                    provenance["runtime_artifacts"],
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
        )


def test_default_baker_fixtures_are_versioned_with_the_repository(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("BAKER_FIXTURES", raising=False)
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)
        root = tmp_path / script.parent.name

        fixtures = baker.resolve_baker_fixtures(root, {})

        assert fixtures == root / "bench_data/baker/endpoints"


def test_baker_fixture_override_remains_explicit(monkeypatch, tmp_path):
    monkeypatch.setenv("BAKER_FIXTURES", str(tmp_path / "environment"))
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        fixtures = baker.resolve_baker_fixtures(
            tmp_path / "root", {"BAKER_FIXTURES": str(tmp_path / "worker")}
        )

        assert fixtures == tmp_path / "worker"


def test_default_petmad_model_matches_baker_barrier_baseline(monkeypatch, tmp_path):
    monkeypatch.delenv("PETMAD_MODEL", raising=False)
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)
        root = tmp_path / script.parent.name

        model = baker.resolve_petmad_model(root, {})

        assert model == root / "bench_data/petmad/pet-mad-v1.1.0.pt"


def test_petmad_model_override_remains_explicit(monkeypatch, tmp_path):
    monkeypatch.setenv("PETMAD_MODEL", str(tmp_path / "environment.pt"))
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)

        model = baker.resolve_petmad_model(
            tmp_path / "root", {"PETMAD_MODEL": str(tmp_path / "worker.pt")}
        )

        assert model == tmp_path / "worker.pt"


def test_collect_input_provenance_hashes_all_pes_inputs(monkeypatch, tmp_path):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)
        reactant = tmp_path / script.parent.name / "reactant.con"
        product = reactant.with_name("product.con")
        model = reactant.with_name("pet-mad-s.pt")
        reactant.parent.mkdir(parents=True)
        reactant.write_bytes(b"reactant")
        product.write_bytes(b"product")
        model.write_bytes(b"model")

        provenance = baker.collect_input_provenance(reactant, product, model)

        assert provenance == {
            "reactant": {
                "path": str(reactant.resolve()),
                "sha256": hashlib.sha256(b"reactant").hexdigest(),
                "size": len(b"reactant"),
            },
            "product": {
                "path": str(product.resolve()),
                "sha256": hashlib.sha256(b"product").hexdigest(),
                "size": len(b"product"),
            },
            "model": {
                "path": str(model.resolve()),
                "sha256": hashlib.sha256(b"model").hexdigest(),
                "size": len(b"model"),
            },
        }


def test_versioned_baker_fixture_manifest_covers_campaign():
    fixture_root = ROOT / "bench_data/baker/endpoints"
    manifest = json.loads(
        (fixture_root.parent / "manifest.json").read_text(encoding="utf-8")
    )

    assert set(manifest["systems"]) == set(manifest["labels"])
    assert len(manifest["labels"]) == 24
    assert manifest["model"] == {
        "checkpoint_url": "https://huggingface.co/lab-cosmo/pet-mad/resolve/v1.1.0/models/pet-mad-v1.1.0.ckpt",
        "checkpoint_sha256": "8d5e1588c70f7a4998940e7b535ab84aeb42c0f2253c889d4af23a1a8c6fd553",
        "exporter": "metatrain 2025.12",
        "archive_member": "results/00_models/pet-mad-v1.1.0.pt",
        "path": "../petmad/pet-mad-v1.1.0.pt",
        "sha256": "25903ad20a4f4648aef557ea339b0fb41d2aae4290c4fa3ab8c5ae59c4b45e8f",
        "size": 13395422,
    }
    for label in manifest["labels"]:
        for endpoint in ("reactant", "product"):
            record = manifest["systems"][label][endpoint]
            path = fixture_root / label / f"{endpoint}.con"
            assert path.is_file()
            assert record["path"] == f"endpoints/{label}/{endpoint}.con"
            assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        saddle = manifest["systems"][label]["saddle"]
        saddle_path = fixture_root.parent / "reference_saddles" / f"{label}.xyz"
        assert saddle_path.is_file()
        assert saddle["path"] == f"reference_saddles/{label}.xyz"
        assert saddle["sha256"] == hashlib.sha256(saddle_path.read_bytes()).hexdigest()


def test_validate_run_id_accepts_unique_slug_and_rejects_path_escape(monkeypatch):
    for script in BAKER_FIRETASKS_SCRIPTS:
        baker = _load_baker_firetasks(monkeypatch, script)
        assert baker.validate_run_id("head709c_np1_120") == "head709c_np1_120"
        with pytest.raises(ValueError):
            baker.validate_run_id("../pass1")
