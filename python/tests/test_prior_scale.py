# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The published dimer prior is explicit, and a bad scale fails loudly."""

import numpy as np
import pytest

import gpr_optim
from gpr_optim import GaussianProcessRegression, InvalidArgumentError
from gpr_optim._api import default_parameters
from gpr_optim._core import canonical_dimer_parameters


def test_default_parameters_store_the_published_prior():
    # Zero is not a sentinel. The densities divide by nu and s2, so the
    # literal matches default_gpr_parameters and gpr_model_config_defaults.
    # canonical_dimer_parameters restates the same values; a dimer dict
    # that omitted them would leave a caller who skips the update at 0.
    params = default_parameters()
    assert params["prior_mu"] == 0.0
    assert params["prior_nu"] == 20.0
    assert params["prior_s2"] == 1.0
    canon = canonical_dimer_parameters(0)
    assert canon["prior_mu"] == 0.0
    assert canon["prior_nu"] == 20.0
    assert canon["prior_s2"] == 1.0


def test_sqrtt_rejects_nonpositive_nu():
    prior = gpr_optim.PriorSqrtt()
    prior.mu = 0.0
    prior.s2 = 1.0
    prior.nu = 0.0
    with pytest.raises(InvalidArgumentError, match="nu"):
        prior.calculate_log_prior(np.array([[1.0]]))


def test_gaussian_rejects_nonpositive_s2():
    prior = gpr_optim.PriorGaussian()
    prior.mu = 0.0
    prior.s2 = 0.0
    with pytest.raises(InvalidArgumentError, match="s2"):
        prior.calculate_log_prior(np.array([[1.0]]))


def _two_atoms():
    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = np.zeros((1, 6))
    cfg.positions[0, 3] = 1.2
    cfg.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    cfg.id = np.array([[0, 1]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
    gpr_optim.initialize_atoms_config(
        cfg, np.array([0, 0], dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )
    return cfg


def test_initialize_rejects_nonpositive_prior():
    params = gpr_optim.default_gpr_parameters()
    params["prior_nu"] = 0.0
    extended_model = GaussianProcessRegression()
    extended_model.initialize(params, _two_atoms())
    with pytest.raises(InvalidArgumentError, match="nu"):
        extended_model.set_model_profile(gpr_optim.GPModelProfile.GPRD_ZBL)

    classic_model = GaussianProcessRegression()
    classic_model.set_model_profile(gpr_optim.GPModelProfile.GPRD_ZBL)
    with pytest.raises(InvalidArgumentError, match="nu"):
        classic_model.initialize(params, _two_atoms())

    params = gpr_optim.default_gpr_parameters()
    params["prior_s2"] = float("nan")
    model = GaussianProcessRegression()
    with pytest.raises(InvalidArgumentError, match="s2"):
        model.initialize(params, _two_atoms())


def test_populate_message_from_toml_defaults_prior_initializes_gp(
    tmp_path, monkeypatch
):
    import importlib.util
    import logging
    import sys
    import types
    from pathlib import Path

    import ase
    import capnp
    from gpr_optim.ase_bridge import make_atoms_configuration

    root = Path(__file__).resolve().parents[2]
    schema = capnp.load(str(root / "schema" / "gprd_params.capnp"))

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
    monkeypatch.setitem(sys.modules, "gprd_params_capnp", schema)

    spec = importlib.util.spec_from_file_location(
        "gen_capnp_params_under_test", root / "schema" / "gen_capnp_params.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    atoms = ase.Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    atoms_cfg = make_atoms_configuration(atoms)
    for idx, cfg in enumerate(
        [
            {"gpr": {"gpSigma2": 1e-4, "prior": {"mu": 0.0}}},
            {"gpr": {"gpSigma2": 1e-4}},
            {},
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

