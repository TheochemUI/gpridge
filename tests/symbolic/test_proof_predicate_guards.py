"""Proof predicates reject false, unresolved and non-Boolean inputs."""

from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest
import sympy as sp


SCRIPTS = (
    "derive_geodesic_idpp_clash_free.py",
    "derive_geodesic_retraction_minimality.py",
    "derive_bayesian_ci_activation.py",
    "derive_calibrated_marginal_convergence.py",
    "derive_np_invariant_reduction.py",
    "derive_inner_uncertainty_halt.py",
)
ROOT = Path(__file__).resolve().parents[2]


@lru_cache
def load_script(name):
    spec = importlib.util.spec_from_file_location(
        name.removesuffix(".py"), ROOT / "scripts" / name
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("condition", [True, sp.true])
def test_predicate_accepts_only_proved_true(script, condition):
    load_script(script).require("proved", condition)


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize(
    "condition",
    [
        False,
        sp.false,
        0,
        sp.Integer(0),
        1,
        sp.Integer(1),
        None,
        sp.Symbol("x", real=True) > 0,
    ],
)
def test_predicate_rejects_false_unknown_and_nonboolean(script, condition):
    with pytest.raises(AssertionError, match="unproved FAILED"):
        load_script(script).require("unproved", condition)


@pytest.mark.parametrize("script", SCRIPTS)
def test_exact_derivation_runs(script, capsys):
    load_script(script).main()
    assert "ALL_CHECKS_PASS" in capsys.readouterr().out


@pytest.mark.parametrize("script", SCRIPTS)
def test_derivation_refuses_a_false_predicate_mutation(script, monkeypatch, capsys):
    module = load_script(script)
    require = module.require

    def false_predicate(name, _condition):
        require(name, False)

    monkeypatch.setattr(module, "require", false_predicate)
    with pytest.raises(AssertionError, match="FAILED"):
        module.main()
    assert "ALL_CHECKS_PASS" not in capsys.readouterr().out


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize(
    "flag,level", [("-O", None), ("-OO", None), (None, "1"), (None, "2")]
)
def test_optimized_derivation_refuses(script, flag, level):
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    if level is not None:
        env["PYTHONOPTIMIZE"] = level
    argv = [sys.executable]
    if flag:
        argv.append(flag)
    result = subprocess.run(
        argv + [str(ROOT / "scripts" / script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert (
        "RuntimeError: symbolic verification requires assertions; omit -O"
        in result.stderr
    )
    assert "ALL_CHECKS_PASS" not in result.stdout
