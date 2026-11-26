#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Check that every gpr_bq_* function is called by a test in C and in each binding.

The symbol list abi/gpr_optim_c.symbols names the functions. The C tests must
spell the C name. Each binding's tests must reach the function through that
binding's own name (a method, an operation string or a wrapper function).
gpr_bq_destroy is reached through the lifetime of the object in the bindings
that destroy a handle automatically; the script then requires the test file
to end an object's lifetime explicitly.

Exit status is 0 with no output problems, 1 otherwise.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

C_TESTS = [ROOT / "tests/capi/CapiC99BqTest.c"]
C_API_FROM_CPP = [ROOT / "tests/gpr/capi/CapiBqCoverageTest.cpp"]
CPP_WRAPPER = [ROOT / "tests/gpr/capi/CapiBqWrapperTest.cpp"]
PYTHON = [ROOT / "python/tests/test_bq_api.py"]
RUST = [ROOT / "rust/gpr_optim-sys/tests/bq_api_coverage.rs"]
R = [ROOT / "r/gpridge/tests/testthat/test-capi.R"]
JULIA = [ROOT / "julia/GPRidge.jl/test/runtests.jl"]
FORTRAN = [ROOT / "tests/fortran/BayesianQuadratureCoverageTest.f90"]

# Name of the function as each binding spells it, keyed by the C name without
# the gpr_bq_ prefix and the _checked suffix. A value is a regular expression.
RENAMES = {
    "python": {
        "config_defaults": r"BQConfig\(",
        "create": r"BayesianQuadrature\(",
        "destroy": r"\bdel \w+",
        "get_lengthscales": r"\.lengthscales\b",
        "get_magn_sigma2": r"\.magn_sigma2\b",
        "get_extra_sigma2": r"\.extra_sigma2\b",
        "set_lengthscales": r"\.lengthscales\s*=",
        "set_magn_sigma2": r"\.magn_sigma2\s*=",
        "set_extra_sigma2": r"\.extra_sigma2\s*=",
        "predict_batch": r"\.predict\(",
        "get_basis": r"\.basis\b",
        "set_basis": r"\.set_basis\(",
    },
    "rust": {
        "config_defaults": r"bq_config_defaults|BqConfig::default|BqConfig\b",
        "create": r"BayesianQuadrature::new",
        "destroy": r"\bdrop\(",
        "predict_batch": r"\.predict_batch\(",
        "get_basis": r"\.basis\(",
    },
    "r": {
        "config_defaults": r"bq_create\(",
        "create": r"bq_create\(",
        "destroy": r"\bgc\(",
        "get_lengthscales": r'"lengthscales"',
        "get_magn_sigma2": r'"magn_sigma2"',
        "get_extra_sigma2": r'"extra_sigma2"',
        "predict_batch": r'bq_predict\(|"predict"',
        "get_basis": r'"get_basis"',
        "integrate_report": r'"integrate_report"|report\s*=\s*TRUE',
        "set_basis": r'bq_set_basis\(|"set_basis"',
    },
    "julia": {
        "config_defaults": r"bq_config_defaults\(",
        "create": r"BayesianQuadrature\(",
        "destroy": r"destroy!\(",
        "get_lengthscales": r"bq_lengthscales\(",
        "get_magn_sigma2": r"bq_magn_sigma2\(",
        "get_extra_sigma2": r"bq_extra_sigma2\(",
        "set_lengthscales": r"bq_set_lengthscales!\(",
        "set_magn_sigma2": r"bq_set_magn_sigma2!\(",
        "set_extra_sigma2": r"bq_set_extra_sigma2!\(",
        "reset": r"bq_reset!\(",
        "train": r"bq_train!\(",
        "train_bounded": r"bq_train_bounded!\(",
        "append": r"bq_append!\(",
        "fit_hyperparameters": r"bq_fit_hyperparameters!\(",
        "predict_batch": r"bq_predict\(",
        "get_basis": r"bq_basis\(",
        "set_basis": r"bq_set_basis!\(",
    },
    "cpp": {
        "config_defaults": r"gpr_bq_config_defaults\(",
        "create": r"BayesianQuadrature::create\(",
        "destroy": r"gpr_bq_destroy\(|\.reset\(\)",
        "get_lengthscales": r"\.lengthscales\(",
        "get_magn_sigma2": r"\.magn_sigma2\(",
        "get_extra_sigma2": r"\.extra_sigma2\(",
        "predict_batch": r"\.predict\(",
        "get_basis": r"\.basis\(",
    },
}


def stem_of(name: str) -> str:
    stem = name[len("gpr_bq_"):]
    return stem[: -len("_checked")] if stem.endswith("_checked") else stem


def pattern(binding: str, stem: str) -> str:
    renames = RENAMES[binding]
    if stem in renames:
        return renames[stem]
    plain = stem[len("get_"):] if stem.startswith("get_") else stem
    if binding == "r":
        return rf'"{stem}"|"{plain}"|bq_{stem}\('
    if binding == "julia":
        return rf"bq_{stem}!?\("
    if binding == "rust":
        return rf"\.{plain}\("
    if binding == "python":
        return rf"\.{plain}\b"
    if binding == "cpp":
        return rf"\.{plain}\("
    raise KeyError(binding)


def read(paths: list[Path]) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in paths if p.exists())


def main() -> int:
    symbols = (ROOT / "abi/gpr_optim_c.symbols").read_text(encoding="utf-8")
    names = [
        line.strip()
        for line in symbols.splitlines()
        if line.startswith("gpr_bq_")
    ]
    problems: list[str] = []
    c_text = read(C_TESTS)
    cpp_c_text = read(C_API_FROM_CPP)
    bodies = {
        "python": read(PYTHON),
        "rust": read(RUST),
        "r": read(R),
        "julia": read(JULIA),
        "fortran": read(FORTRAN),
        "cpp": read(CPP_WRAPPER),
    }
    for name in names:
        call = re.compile(rf"\b{name}\s*\(")
        if not call.search(c_text):
            problems.append(f"{name}: no call in the C99 test")
        if not call.search(cpp_c_text):
            problems.append(f"{name}: no call in the C API test")
        stem = stem_of(name)
        for binding, body in bodies.items():
            if binding == "fortran":
                regex = rf"\bc_{name}\s*\("
            else:
                regex = pattern(binding, stem)
            if not re.search(regex, body):
                problems.append(f"{name}: no call through the {binding} binding")
    print(f"{len(names)} gpr_bq_* functions checked")
    for line in problems:
        print(f"  {line}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
