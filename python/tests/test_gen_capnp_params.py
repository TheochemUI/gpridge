import importlib.util
import logging
import os
import subprocess
import sys
import tomllib
import types
from pathlib import Path

import capnp

ROOT = Path(__file__).resolve().parents[2]


def _load_gen_capnp_params(monkeypatch, schema_module):
    tomli_mod = types.ModuleType("tomli")
    rich_mod = types.ModuleType("rich")
    rich_logging = types.ModuleType("rich.logging")
    rich_console = types.ModuleType("rich.console")

    class _DummyHandler(logging.NullHandler):
        def __init__(self, *args, **kwargs):
            super().__init__()

    class _DummyConsole:
        def __init__(self, *args, **kwargs):
            pass

    rich_logging.RichHandler = _DummyHandler
    rich_console.Console = _DummyConsole

    monkeypatch.setitem(sys.modules, "tomli", tomli_mod)
    monkeypatch.setitem(sys.modules, "rich", rich_mod)
    monkeypatch.setitem(sys.modules, "rich.logging", rich_logging)
    monkeypatch.setitem(sys.modules, "rich.console", rich_console)
    monkeypatch.setitem(sys.modules, "gprd_params_capnp", schema_module)

    spec = importlib.util.spec_from_file_location(
        "gen_capnp_params_under_test", ROOT / "schema" / "gen_capnp_params.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_generated_schema_hint_names_the_dimer_schema(tmp_path):
    (tmp_path / "tomli.py").write_text("")
    (tmp_path / "capnp.py").write_text("")
    rich = tmp_path / "rich"
    rich.mkdir()
    (rich / "__init__.py").write_text("")
    (rich / "logging.py").write_text("class RichHandler: pass\n")
    (rich / "console.py").write_text("class Console: pass\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, str(ROOT / "schema" / "gen_capnp_params.py")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "gprd_params.capnp" in result.stderr
    assert "gpr_dimer.capnp" not in result.stderr


def test_populate_message_from_toml_defaults_prior(tmp_path, monkeypatch):
    schema = capnp.load(str(ROOT / "schema" / "gprd_params.capnp"))
    module = _load_gen_capnp_params(monkeypatch, schema)

    cases = [
        {"gpr": {"gpSigma2": 1e-4, "prior": {"mu": 0.0}}},
        {"gpr": {"gpSigma2": 1e-4}},
    ]
    for idx, cfg in enumerate(cases):
        out = tmp_path / f"gen_{idx}.bin"
        msg = module.populate_message_from_toml(cfg)
        with out.open("wb") as handle:
            msg.write(handle)
        with out.open("rb") as handle:
            loaded = schema.InputParameters.read(handle)
        assert loaded.gpr._has("prior")
        assert loaded.gpr.prior.mu == 0.0
        assert loaded.gpr.prior.nu == 20.0
        assert loaded.gpr.prior.s2 == 1.0

    # Committed old-layout binary still decodes without XOR corruption.
    with (ROOT / "input" / "capnp_params.bin").open("rb") as handle:
        shipped = schema.InputParameters.read(handle)
    assert shipped.gpr.prior.mu == 0.0
    assert shipped.gpr.prior.nu == 20.0
    assert shipped.gpr.prior.s2 == 1.0


def test_populate_message_from_toml_defaults_prior_initializes_gp(
    tmp_path, monkeypatch
):
    schema = capnp.load(str(ROOT / "schema" / "gprd_params.capnp"))
    module = _load_gen_capnp_params(monkeypatch, schema)

    import ase
    import gpr_optim
    from gpr_optim._api import default_parameters
    from gpr_optim._core import GaussianProcessRegression
    from gpr_optim.ase_bridge import make_atoms_configuration

    assert gpr_optim is not None
    atoms = ase.Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    atoms_cfg = make_atoms_configuration(atoms)
    for idx, cfg in enumerate(
        [
            {"gpr": {"gpSigma2": 1e-4, "prior": {"mu": 0.0}}},
            {"gpr": {"gpSigma2": 1e-4}},
        ]
    ):
        out = tmp_path / f"gen_{idx}.bin"
        msg = module.populate_message_from_toml(cfg)
        with out.open("wb") as handle:
            msg.write(handle)
        with out.open("rb") as handle:
            loaded = schema.InputParameters.read(handle)
        params = default_parameters()
        params["prior_mu"] = float(loaded.gpr.prior.mu)
        params["prior_nu"] = float(loaded.gpr.prior.nu)
        params["prior_s2"] = float(loaded.gpr.prior.s2)
        gp = GaussianProcessRegression()
        gp.initialize(params, atoms_cfg)


def test_cibuildwheel_test_requires_lists_pycapnp():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    test_requires = pyproject["tool"]["cibuildwheel"]["test-requires"]
    assert any(
        req == "pycapnp" or req.startswith(("pycapnp>", "pycapnp=", "pycapnp~"))
        for req in test_requires
    )

