# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

"""TOML schema drift and behavior checks."""

import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import jsonschema

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "schema" / "toml-config.schema.json"


def _validator_cls() -> Any:
    for name in (
        "Draft202012Validator",
        "Draft201909Validator",
        "Draft7Validator",
        "Draft6Validator",
        "Draft4Validator",
    ):
        cls = getattr(jsonschema, name, None)
        if cls is not None:
            return cls
    raise RuntimeError("jsonschema does not provide a supported draft validator")


def _validator() -> Any:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    cls = _validator_cls()
    cls.check_schema(schema)
    return cls(schema)


def _schema_errors(validator: Any, text: str) -> list[str]:
    data = tomllib.loads(text)
    return [error.message for error in validator.iter_errors(data)]


def test_toml_json_schema_has_no_drift():
    result = subprocess.run(
        [sys.executable, "scripts/gen_toml_json_schema.py", "--check"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_schema_nests_subtables_and_enforces_enums():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    props = schema["properties"]
    # Dot-qualified table names must become nested objects.
    assert "band.lbfgs" not in props
    assert "band.mmf" not in props
    assert "gp.hssvd" not in props
    assert "oracle.metatomic" not in props
    assert "lbfgs" in props["band"]["properties"]
    assert "mmf" in props["band"]["properties"]
    assert "hssvd" in props["gp"]["properties"]
    assert "metatomic" in props["oracle"]["properties"]

    expected_enums = {
        ("band", "mode"): {"standard", "aie", "oie", "gp_aie", "gp_oie"},
        ("band", "convergence_force_norm"): {
            "",
            "auto",
            "l2",
            "l2_norm",
            "l2Norm",
            "linf",
            "linf_norm",
            "linfNorm",
            "max_force_on_atom",
            "maxForceOnAtom",
        },
        ("acquisition", "kind"): {
            "ucb",
            "imspe",
            "ei",
            "max_variance",
            "max_force",
            "thompson",
            "priorityCascade",
            "priority_cascade",
            "tpe",
            "psbax",
        },
        ("uncertainty", "mode"): {
            "laplace",
            "laplace-slice",
            "laplace_slice",
            "eb",
            "svgd",
            "bma",
            "map",
        },
        ("uncertainty", "variance_arm"): {
            "psis",
            "psis-random",
            "psis_random",
            "delta",
            "delta-method",
            "delta_method",
            "none",
            "psis-deterministic",
            "psis_deterministic",
        },
        ("gp", "hyperparameter_mode"): {"map_lbfgs", "lbfgs", "bb", "scg", "inla"},
        ("gp", "hyperparameter_objective"): {
            "loo",
            "loocv",
            "loo_cv",
            "blockLoo",
            "block_loo",
            "local-loo",
            "local_loo",
            "nlml",
        },
        ("trust", "metric"): {"max1dlog", "max_1d_log", "rmsd", "emd"},
    }
    for path, values in expected_enums.items():
        node = props
        for segment in path:
            node = node[segment]["properties"] if segment != path[-1] else node[segment]
        assert set(node["enum"]) == values

    assert props["uncertainty"]["properties"]["rff_features"] == {
        "oneOf": [
            {
                "type": ["integer", "number"],
                "multipleOf": 1,
                "minimum": 0,
                "maximum": 2147483647,
            },
            {"type": "string", "enum": ["auto"]},
        ]
    }
    assert props["band"]["properties"]["nimages"] == {
        "type": ["integer", "number"],
        "multipleOf": 1,
        "minimum": -2147483648,
        "maximum": 2147483647,
    }
    assert props["linalg"]["properties"]["threads"] == {
        "type": ["integer", "number"],
        "multipleOf": 1,
        "minimum": 1,
        "maximum": 2147483647,
    }
    assert props["uncertainty"]["properties"]["rff_force_tol_fraction"] == {
        "type": "number",
        "minimum": 0,
        "exclusiveMaximum": 1,
        "not": {"type": "number", "minimum": 0, "exclusiveMaximum": 0},
    }
    assert props["band"]["properties"]["lbfgs"]["properties"]["newton_agreement"] == {
        "type": "number",
        "minimum": 0,
        "maximum": 1.7976931348623157e308,
        "not": {"type": "number", "minimum": 0, "exclusiveMaximum": 0},
    }
    assert props["run"]["properties"]["seed"] == {
        "type": ["integer", "number"],
        "multipleOf": 1,
        "minimum": 0,
        "maximum": 4294967295,
    }


def test_schema_validates_rff_features_integral_numbers_and_convergence_force_norm():
    validator = _validator()
    for valid_rff in ("0", "1", "64", "64.0", '"auto"'):
        assert (
            _schema_errors(validator, f"[uncertainty]\nrff_features = {valid_rff}\n")
            == []
        )
    for invalid_rff in ("-1", '"bogus"', "true", "1.5"):
        assert _schema_errors(
            validator, f"[uncertainty]\nrff_features = {invalid_rff}\n"
        )

    for valid_int in ("3", "3.0"):
        assert _schema_errors(validator, f"[band]\nnimages = {valid_int}\n") == []
    for invalid_int in ("3.5", '"3"', "true", "2147483648", "-2147483649"):
        assert _schema_errors(validator, f"[band]\nnimages = {invalid_int}\n")
    assert _schema_errors(validator, "[run]\nseed = -1\n")
    assert _schema_errors(validator, "[linalg]\nthreads = 0\n")
    assert _schema_errors(validator, "[uncertainty]\nrff_force_tol_fraction = 1.0\n")
    assert _schema_errors(validator, "[band.lbfgs]\nnewton_agreement = -1\n")
    assert (
        _schema_errors(validator, "[band.lbfgs]\nnewton_agreement = 0\n") == []
    )
    assert (
        _schema_errors(validator, "[band.lbfgs]\nnewton_agreement = 1.25\n") == []
    )
    for nonfinite in ("inf", "-inf", "nan"):
        assert _schema_errors(
            validator, f"[band.lbfgs]\nnewton_agreement = {nonfinite}\n"
        )
        assert _schema_errors(
            validator, f"[uncertainty]\nrff_force_tol_fraction = {nonfinite}\n"
        )
    for policy in ("raw", "RAW", "AlWaYs", "ADAPTIVE"):
        assert (
            _schema_errors(validator, f'[oracle.metatomic]\nso3_policy = "{policy}"\n')
            == []
        )

    for alias in (
        "",
        "auto",
        "l2",
        "l2_norm",
        "l2Norm",
        "linf",
        "linf_norm",
        "linfNorm",
        "max_force_on_atom",
        "maxForceOnAtom",
    ):
        assert (
            _schema_errors(validator, f'[band]\nconvergence_force_norm = "{alias}"\n')
            == []
        )
    assert _schema_errors(validator, '[band]\nconvergence_force_norm = "l1"\n')


def test_schema_accepts_docs_examples_and_fuzz_positive_seeds():
    validator = _validator()
    docs = (ROOT / "docs" / "configuration.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```toml[^\n]*\n(.*?)\n```", docs, flags=re.S)
    assert blocks, "expected at least one TOML example in docs/configuration.md"
    for block in blocks:
        assert _schema_errors(validator, block) == []

    for name in ("minimal", "representative"):
        text = (ROOT / "tests" / "fuzz" / "corpus" / "toml" / name).read_text(
            encoding="utf-8"
        )
        assert _schema_errors(validator, text) == []


def test_schema_rejects_invalid_fuzz_seeds_and_typo_keys():
    validator = _validator()
    date_times = (ROOT / "tests" / "fuzz" / "corpus" / "toml" / "date-times").read_text(
        encoding="utf-8"
    )
    assert _schema_errors(validator, date_times)

    assert _schema_errors(validator, "[band]\nmax_iteration = 3\n")
