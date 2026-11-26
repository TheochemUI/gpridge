# SPDX-License-Identifier: MIT
"""Runtime configuration, introspection, oracle failure and stub coverage
through the nanobind module.

The searches run on the Muller-Brown surface through a Python oracle, so a
failure in the callback crosses the boundary twice: into the C++ search as
a rejected trial, and back out as a Python exception once the search gives
up.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

import gpr_optim._core as core  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REACTANT = np.array([-0.558224, 1.441726])
PRODUCT = np.array([0.623499, 0.028038])


def muller_brown(x):
    a = np.array([-200.0, -100.0, -170.0, 15.0])
    b = np.array([-1.0, -1.0, -6.5, 0.7])
    c = np.array([0.0, 0.0, 11.0, 0.6])
    d = np.array([-10.0, -10.0, -6.5, 0.7])
    x0 = np.array([1.0, 0.0, -0.5, -1.0])
    y0 = np.array([0.0, 0.5, 1.5, 1.0])
    dx, dy = x[0] - x0, x[1] - y0
    terms = a * np.exp(b * dx**2 + c * dx * dy + d * dy**2)
    gx = np.sum(terms * (2 * b * dx + c * dy))
    gy = np.sum(terms * (c * dx + 2 * d * dy))
    return float(np.sum(terms)), np.array([gx, gy])


def standard_config():
    config = core.GPNEBConfig()
    config.mode = core.NEBMode.Standard
    config.verbose = False
    config.max_outer_iter = 400
    config.conv_tol = 0.5
    return config


@pytest.fixture(autouse=True)
def restore_runtime():
    yield
    core.set_linalg_mode("reproducible")
    core.set_training_product("")


def test_linalg_mode_round_trip_and_rejection():
    assert core.linalg_mode() == "reproducible"
    core.set_linalg_mode("library")
    assert core.linalg_mode() == "library"
    with pytest.raises(ValueError, match="fastest"):
        core.set_linalg_mode("fastest")
    assert core.linalg_mode() == "library"
    assert core.GPNEBConfig().linalg_mode == core.LinalgMode.REPRODUCIBLE


def test_linalg_threads_rejects_zero():
    with pytest.raises(ValueError):
        core.set_linalg_threads(0)
    core.set_linalg_threads(1)


def test_training_product_selection_and_errors():
    assert not core.training_product_configured()
    with pytest.raises(ValueError):
        core.set_training_product("scheme2:quad")
    with pytest.raises(RuntimeError):
        core.set_training_product("/nonexistent/libproduct.so")
    assert not core.training_product_configured()
    core.set_training_product("scheme2:fp64")
    assert core.training_product_configured()
    core.set_training_product("")
    assert not core.training_product_configured()


def test_introspection():
    found = re.findall(
        r"^[ \t]*version: '([0-9]+\.[0-9]+\.[0-9]+)',[ \t]*$",
        (ROOT / "meson.build").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert found == [core.__version__]
    assert core.backend_name() in {
        "eigen",
        "scalapack",
        "slate",
        "kokkos",
        "cusolver",
        "stdpar",
        "cholmod",
    }
    lines = core.abi_report()
    assert lines and all(line.startswith("[startup] abi ") for line in lines)
    core.check_abi()


def test_component_registry_is_self_identifying():
    record = core.component_registry()
    document = json.loads(record["canonical_json"])
    assert document["components"] == record["components"]
    assert document["sha256"] == record["sha256"]
    digest = document.pop("sha256")
    body = json.dumps(document, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(body.encode()).hexdigest() == digest


def test_muller_brown_neb_through_python_oracle():
    calls = []

    def oracle(x):
        calls.append(1)
        return muller_brown(x)

    result = core.gp_neb(oracle, REACTANT, PRODUCT, 7, standard_config())
    assert result.converged
    assert result.convergence_status in {"force_tolerance", "model_noise_floor"}
    assert len(result.image_energies()) == 9
    assert abs(result.barrier_energy - 106.0) < 12.0
    assert result.oracle_calls == len(calls)


def test_an_oracle_that_never_recovers_raises():
    calls = []

    def oracle(x):
        calls.append(1)
        if len(calls) > 4:
            raise FloatingPointError("surface unavailable")
        return muller_brown(x)

    with pytest.raises(RuntimeError, match="surface unavailable"):
        core.gp_neb(oracle, REACTANT, PRODUCT, 7, standard_config())


def test_a_non_finite_energy_during_relaxation_is_a_rejected_trial():
    # The nine images of the initial band are calls 1 to 9; a failure there
    # has no measured state to fall back to. Call 15 is a relaxation step.
    calls = []

    def oracle(x):
        calls.append(1)
        energy, gradient = muller_brown(x)
        if len(calls) == 15:
            return math.nan, gradient
        return energy, gradient

    result = core.gp_neb(oracle, REACTANT, PRODUCT, 7, standard_config())
    assert len(calls) > 15
    assert result.converged
    assert abs(result.barrier_energy - 106.0) < 12.0


def test_a_non_finite_energy_in_the_initial_band_raises():
    def oracle(x):
        energy, gradient = muller_brown(x)
        return math.nan, gradient

    with pytest.raises(RuntimeError, match="oracle"):
        core.gp_neb(oracle, REACTANT, PRODUCT, 7, standard_config())


def stub_names():
    tree = ast.parse((ROOT / "python/gpr_optim/_core.pyi").read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def test_every_public_symbol_has_a_stub():
    public = {
        name for name in dir(core) if not name.startswith("_") or name == "__version__"
    }
    missing = sorted(public - stub_names())
    assert not missing, f"_core.pyi lacks {missing}"


def test_every_stub_names_a_symbol():
    stale = sorted(name for name in stub_names() if not hasattr(core, name))
    assert not stale, f"_core.pyi declares {stale}, which _core lacks"
