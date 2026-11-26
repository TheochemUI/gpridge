import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "prepare_petmad_assets.py"


def load_module():
    spec = importlib.util.spec_from_file_location("prepare_petmad_assets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_default_petmad_assets_are_repo_local():
    module = load_module()

    assets = module.default_petmad_assets(ROOT)

    assert assets["pos"] == ROOT / "bench_data" / "petmad" / "d016_pos.con"
    assert assets["orient"] == ROOT / "bench_data" / "petmad" / "d016_direction.dat"
    assert assets["config"] == ROOT / "bench_data" / "petmad" / "d016_params.bin"
    assert assets["model"] == ROOT / "bench_data" / "petmad" / "pet-mad-s-v1.5.0.pt"
    for path in assets.values():
        assert str(path).startswith(str(ROOT))


def test_write_capnp_params_from_toml(tmp_path):
    import capnp

    module = load_module()
    output = tmp_path / "d016_params.bin"

    module.write_capnp_params(
        config_toml=ROOT / "bench_data" / "petmad" / "d016_params.toml",
        schema_path=ROOT / "schema" / "gprd_params.capnp",
        output_path=output,
    )

    assert output.exists()
    assert output.stat().st_size > 0

    schema = capnp.load(str(ROOT / "schema" / "gprd_params.capnp"))
    with output.open("rb") as handle:
        message = schema.InputParameters.read(handle)

    assert message.problem.actdistFro == 30.3
    assert message.problem.dimerSep == 0.01
    assert message.problem.relaxation.warmupFromInitialLocation == 0
    assert message.problem.relaxation.warmupFromInitHyperparameters == 1
    assert message.gpr.gpSigma2 == 1.0e-5
    assert message.optimizer.maxIter == 400
    assert message.earlyStopping.distMetric == "emd"
    assert message.earlyStopping.threshold == 0.1
    assert message.earlyStopping.useAdaptiveThreshold is False
    assert message.earlyStopping.adaptiveA == 1.3
    assert message.earlyStopping.adaptiveFloor == 0.25
    assert message.earlyStopping.tMin == 0.15
    assert message.earlyStopping.deltaExplore == 0.35
    assert message.earlyStopping.halfLife == 50


def test_write_capnp_params_missing_prior_defaults_and_initializes(tmp_path):
    import capnp

    module = load_module()
    schema_path = ROOT / "schema" / "gprd_params.capnp"
    schema = capnp.load(str(schema_path))

    for name, toml_text in [
        ("partial_prior.toml", "[gpr]\ngpSigma2 = 1e-4\n\n[gpr.prior]\nmu = 0.0\n"),
        ("omitted_prior.toml", "[gpr]\ngpSigma2 = 1e-4\n"),
        ("omitted_gpr.toml", "[optimizer]\nmaxIter = 10\n"),
    ]:
        toml_path = tmp_path / name
        out_path = tmp_path / (name + ".bin")
        toml_path.write_text(toml_text, encoding="utf-8")
        module.write_capnp_params(
            config_toml=toml_path,
            schema_path=schema_path,
            output_path=out_path,
        )
        with out_path.open("rb") as handle:
            loaded = schema.InputParameters.read(handle)
        assert loaded.gpr._has("prior")
        assert loaded.gpr.prior.mu == 0.0
        assert loaded.gpr.prior.nu == 20.0
        assert loaded.gpr.prior.s2 == 1.0

    import ase
    import gpr_optim
    from gpr_optim._api import default_parameters
    from gpr_optim._core import GaussianProcessRegression
    from gpr_optim.ase_bridge import make_atoms_configuration

    assert gpr_optim is not None
    atoms = ase.Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    atoms_cfg = make_atoms_configuration(atoms)
    for name in ("partial_prior.toml", "omitted_prior.toml", "omitted_gpr.toml"):
        with (tmp_path / (name + ".bin")).open("rb") as handle:
            loaded = schema.InputParameters.read(handle)
        params = default_parameters()
        params["prior_mu"] = float(loaded.gpr.prior.mu)
        params["prior_nu"] = float(loaded.gpr.prior.nu)
        params["prior_s2"] = float(loaded.gpr.prior.s2)
        gp = GaussianProcessRegression()
        gp.initialize(params, atoms_cfg)


def test_export_upet_model_uses_pinned_petmad_release(tmp_path, monkeypatch):
    module = load_module()
    calls = []

    class FakeUpet:
        @staticmethod
        def save_upet(**kwargs):
            calls.append(kwargs)

    monkeypatch.setitem(sys.modules, "upet", FakeUpet)

    output = tmp_path / "pet-mad-s-v1.5.0.pt"
    module.export_upet_model(output)

    assert calls == [
        {
            "model": "pet-mad",
            "size": "s",
            "version": "1.5.0",
            "output": str(output),
        }
    ]
