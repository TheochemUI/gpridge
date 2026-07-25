import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "bench/fireworks/scripts/baker_firetasks.py"
ENDPOINT_SET_SHA256 = (
    "1c0c3db9dbedfc33530f4a3e673135e071d70f3ea7ea4ca679fdf65b9a27c92e"
)


def _load_baker_firetasks(monkeypatch):
    fireworks = types.ModuleType("fireworks")

    class FiretaskBase(dict):
        pass

    class FWAction:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fireworks.FiretaskBase = FiretaskBase
    fireworks.FWAction = FWAction
    fireworks.explicit_serialize = lambda cls: cls
    monkeypatch.setitem(sys.modules, "fireworks", fireworks)

    spec = importlib.util.spec_from_file_location("baker_firetasks", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fingerprint(data: bytes) -> dict[str, int | str]:
    return {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def test_manifest_pins_exact_materials_cloud_archive_inputs(monkeypatch):
    baker = _load_baker_firetasks(monkeypatch)
    manifest = json.loads(
        (ROOT / "bench_data/baker/manifest.json").read_text(encoding="utf-8")
    )

    assert manifest["schema_version"] == 2
    assert manifest["source"]["authority"] == "materials_cloud_archive"
    assert manifest["source"]["record_id"] == "6a71t-p8d49"
    assert manifest["source"]["archive_id"] == "2026.29"
    assert manifest["source"]["doi"] == "10.24435/materialscloud:6q-ev"
    assert manifest["source"]["archive"] == {
        "filename": "eonRuns_results.tar.xz",
        "md5": "b050f27b4093cef3196d690c2cbe0b44",
        "size": 664530476,
    }
    assert manifest["labels"] == baker.BAKER_LABELS
    assert list(manifest["systems"]) == baker.BAKER_LABELS

    member_template = "results/01_endpoints/{label}/{role}.con"
    hash_lines = []
    for label in baker.BAKER_LABELS:
        for role in ("reactant", "product"):
            record = manifest["systems"][label][role]
            member = member_template.format(label=label, role=role)
            path = ROOT / "bench_data/baker" / record["path"]
            actual = _fingerprint(path.read_bytes())
            assert record["archive_member"] == member
            assert actual == {
                "sha256": record["sha256"],
                "size": record["size"],
            }
            hash_lines.append(f"{record['sha256']}  {member}")

    endpoint_set = hashlib.sha256(
        ("\n".join(hash_lines) + "\n").encode()
    ).hexdigest()
    assert endpoint_set == ENDPOINT_SET_SHA256
    assert manifest["model"]["archive_member"] == (
        "results/00_models/pet-mad-v1.1.0.pt"
    )
    assert manifest["model"]["sha256"] == (
        "25903ad20a4f4648aef557ea339b0fb41d2aae4290c4fa3ab8c5ae59c4b45e8f"
    )
    assert manifest["model"]["size"] == 13395422


def _write_synthetic_contract(root: Path, baker) -> dict[str, Path]:
    artifacts = {
        "reactant": root / "inputs/reactant.con",
        "product": root / "inputs/product.con",
        "model": root / "inputs/pet-mad-v1.1.0.pt",
    }
    payloads = {
        "reactant": b"archive reactant",
        "product": b"archive product",
        "model": b"archive model",
    }
    for name, path in artifacts.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payloads[name])

    systems = {}
    for label in baker.BAKER_LABELS:
        systems[label] = {}
        for role in ("reactant", "product"):
            payload = payloads[role] if label == baker.BAKER_LABELS[0] else b"unused"
            systems[label][role] = {
                "path": f"endpoints/{label}/{role}.con",
                "archive_member": f"results/01_endpoints/{label}/{role}.con",
                **_fingerprint(payload),
            }

    manifest = {
        "schema_version": 2,
        "source": {
            "authority": "materials_cloud_archive",
            "record_id": "6a71t-p8d49",
            "archive_id": "2026.29",
            "doi": "10.24435/materialscloud:6q-ev",
            "archive": {
                "filename": "eonRuns_results.tar.xz",
                "md5": "b050f27b4093cef3196d690c2cbe0b44",
                "size": 664530476,
            },
        },
        "labels": baker.BAKER_LABELS,
        "systems": systems,
        "model": {
            "path": "../petmad/pet-mad-v1.1.0.pt",
            "archive_member": "results/00_models/pet-mad-v1.1.0.pt",
            **_fingerprint(payloads["model"]),
        },
    }
    manifest_path = root / "bench_data/baker/manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    return artifacts


@pytest.mark.parametrize("tampered", ["reactant", "product", "model"])
def test_campaign_rejects_inputs_outside_archive_contract(
    monkeypatch, tmp_path, tampered
):
    baker = _load_baker_firetasks(monkeypatch)
    artifacts = _write_synthetic_contract(tmp_path, baker)
    artifacts[tampered].write_bytes(b"same-size-tamper")

    with pytest.raises(ValueError, match=rf"{tampered}.*Baker input contract"):
        baker.validate_baker_input_contract(
            tmp_path,
            baker.BAKER_LABELS[0],
            artifacts["reactant"],
            artifacts["product"],
            artifacts["model"],
        )


def test_campaign_accepts_and_records_exact_archive_inputs(monkeypatch, tmp_path):
    baker = _load_baker_firetasks(monkeypatch)
    artifacts = _write_synthetic_contract(tmp_path, baker)

    validated = baker.validate_baker_input_contract(
        tmp_path,
        baker.BAKER_LABELS[0],
        artifacts["reactant"],
        artifacts["product"],
        artifacts["model"],
    )

    assert validated["archive"] == {
        "record_id": "6a71t-p8d49",
        "archive_id": "2026.29",
        "doi": "10.24435/materialscloud:6q-ev",
        "filename": "eonRuns_results.tar.xz",
        "md5": "b050f27b4093cef3196d690c2cbe0b44",
        "size": 664530476,
    }
    assert validated["artifacts"]["model"]["sha256"] == _fingerprint(
        b"archive model"
    )["sha256"]


def test_baker_task_validates_contract_before_launch(monkeypatch, tmp_path):
    baker = _load_baker_firetasks(monkeypatch)
    label = baker.BAKER_LABELS[0]
    fixtures = tmp_path / "fixtures"
    model = tmp_path / "model.pt"
    for path in (
        fixtures / label / "reactant.con",
        fixtures / label / "product.con",
        model,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"present")

    def reject(*args, **kwargs):
        raise RuntimeError("contract validation sentinel")

    monkeypatch.setattr(
        baker, "validate_baker_input_contract", reject, raising=False
    )
    monkeypatch.setenv("FW_LAUNCH_DIR", str(tmp_path / "launches"))
    task = baker.GprnBakerNebTask(label=label, pass_id="contract-test")
    fw_spec = {
        "_fw_env": {
            "GPR_OPTIM_ROOT": str(tmp_path),
            "BAKER_FIXTURES": str(fixtures),
            "PETMAD_MODEL": str(model),
            "GPRN_BIN": "/bin/true",
        }
    }

    with pytest.raises(RuntimeError, match="contract validation sentinel"):
        task.run_task(fw_spec)
