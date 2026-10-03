"""Reject broken grouped derivatives and incomplete arithmetic certificates."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def derivation():
    return load_script("derive_grouped_pair_contraction")


@pytest.fixture
def checker():
    return load_script("check_grouped_pair_contraction")


@pytest.mark.parametrize(
    "name",
    [
        "verify_spatial_blocks",
        "verify_length_differentials",
        "verify_grouping_and_contractions",
        "verify_tied_chain_rule",
        "verify_masked_scatter",
    ],
)
def test_exact_derivations(derivation, name):
    getattr(derivation, name)()


@pytest.mark.parametrize("mutation", ["mixed_sign", "missing_distance", "right_sign"])
def test_length_derivation_rejects_mutations(derivation, monkeypatch, mutation):
    original = derivation.length_derivative

    def changed(kernel, value, g, h, bucket):
        result = original(kernel, value, g, h, bucket)
        if mutation == "mixed_sign":
            result[1:, 1:] += 8 * kernel * bucket[3]
        elif mutation == "missing_distance":
            result -= 2 * bucket[0] * value
        else:
            result[0, 1:] += 4 * kernel * bucket[2].T
        return result

    monkeypatch.setattr(derivation, "length_derivative", changed)
    with pytest.raises(AssertionError, match="fine log-length differential"):
        derivation.verify_length_differentials()


def certificate_text(checker):
    return "\n".join(
        f"CHECK {name} true"
        for name, count in checker.EXPECTED.items()
        for _ in range(count)
    )


def test_all_certificates_required(checker):
    assert checker.verify_certificates(certificate_text(checker)) == 72


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "false", "unknown", "diagnostic"]
)
def test_invalid_certificates_fail(checker, mutation):
    lines = certificate_text(checker).splitlines()
    if mutation == "missing":
        lines.pop()
    elif mutation == "duplicate":
        lines.append(lines[0])
    elif mutation == "false":
        lines[0] = lines[0].replace("true", "false")
    elif mutation == "unknown":
        lines[0] = "CHECK unexpected true"
    else:
        lines.append("Warning: syntax error")
    with pytest.raises(ValueError):
        checker.verify_certificates("\n".join(lines))


def test_child_failure_diagnostics_are_visible(checker, monkeypatch, capsys):
    calls = 0

    def child(argv, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return subprocess.CompletedProcess(argv, 0)
        return subprocess.CompletedProcess(
            argv, 2, "syntax diagnostic\n", "child stderr\n"
        )

    monkeypatch.setattr(checker.subprocess, "run", child)
    with pytest.raises(subprocess.CalledProcessError) as exc:
        checker.main()
    assert exc.value.returncode == 2
    captured = capsys.readouterr()
    assert "syntax diagnostic" in captured.err
    assert "child stderr" in captured.err


@pytest.mark.parametrize(
    "script",
    [
        "derive_grouped_pair_contraction.py",
        "derive_tied_length_scales.py",
        "check_grouped_pair_contraction.py",
    ],
)
@pytest.mark.parametrize(
    "flag,level", [("-O", None), ("-OO", None), (None, "1"), (None, "2")]
)
def test_optimized_python_refuses(script, flag, level):
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    if level is not None:
        env["PYTHONOPTIMIZE"] = level
    argv = (
        [sys.executable] + ([flag] if flag else []) + [str(ROOT / "scripts" / script)]
    )
    result = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert "verification requires assertions" in result.stderr.lower()
    assert "PASS:" not in result.stdout
