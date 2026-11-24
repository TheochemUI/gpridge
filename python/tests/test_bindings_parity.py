# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Machine-checked C API bindings parity test so drift fails CI."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_checker():
    spec = importlib.util.spec_from_file_location(
        "check_bindings_parity", ROOT / "scripts" / "check_bindings_parity.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bindings_parity_against_c_header():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_bindings_parity.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


def test_parity_checker_names_binding_and_missing_symbol_on_drift():
    mod = _load_checker()
    spec = mod.parse_c_header()
    spec["functions"].append("gpr_model_train_and_calibrate_checked")
    spec["enums"]["gpr_dimer_stop_t"].append(("GPR_DIMER_STOP_WALL_CLOCK_LIMIT", 13))
    spec["structs"]["gpr_dimer_report_t"].append("wall_clock_seconds")

    payload, rc = mod.run_all(spec)
    assert rc == 1
    for binding in ("cpp", "fortran", "rust", "r", "julia", "python"):
        info = payload["bindings"][binding]
        assert info["ok"] is False
        joined = "\n".join(info["errors"])
        assert f"{binding}:" in joined
        assert "gpr_model_train_and_calibrate_checked" in joined
        if binding != "rust":
            assert "GPR_DIMER_STOP_WALL_CLOCK_LIMIT" in joined
        if binding in ("fortran", "r", "julia"):
            assert "wall_clock_seconds" in joined


def test_parity_checker_detects_python_signature_status_and_ownership_drift(tmp_path):
    mod = _load_checker()
    spec = mod.parse_c_header()
    orig_root = mod.ROOT
    try:
        # Mirror python/ subtree with one signature, status, and ownership regression.
        fake_root = tmp_path / "repo"
        py_dir = fake_root / "python" / "gpr_optim"
        (py_dir / "gp").mkdir(parents=True)
        (py_dir / "neb").mkdir(parents=True)
        (py_dir / "dimer").mkdir(parents=True)
        for rel in (
            "python/gpr_optim/_core.cpp",
            "python/gpr_optim/_core.pyi",
            "python/gpr_optim/errors.py",
            "python/gpr_optim/gp/_model.py",
            "python/gpr_optim/neb/_driver.py",
            "python/gpr_optim/neb/_local.py",
            "python/gpr_optim/dimer/_driver.py",
            "python/gpr_optim/session.py",
            "python/gpr_optim/_api.py",
            "python/gpr_optim/__init__.py",
        ):
            src = (orig_root / rel).read_text(encoding="utf-8")
            if rel.endswith("_core.pyi"):
                # Drop with_variance parameter from predict_batch stub
                src = src.replace("with_variance: bool = True,", "")
            elif rel.endswith("_core.cpp"):
                # Break ownership rv_policy::copy on get_alpha
                src = src.replace("nb::rv_policy::copy,", "nb::rv_policy::reference,")
            (fake_root / rel).write_text(src, encoding="utf-8")

        mod.ROOT = fake_root
        res = mod.check_python(spec)
        assert res["ok"] is False
        joined = "\n".join(res["errors"])
        assert "with_variance" in joined
        assert "nb::rv_policy::copy" in joined
    finally:
        mod.ROOT = orig_root


def test_parity_checker_detects_cpp_wrapper_abi_banner_drift(tmp_path):
    mod = _load_checker()
    spec = mod.parse_c_header()
    orig_root = mod.ROOT
    try:
        fake_root = tmp_path / "repo"
        (fake_root / "gpr" / "capi").mkdir(parents=True)
        (fake_root / "include" / "gpr_optim").mkdir(parents=True)
        hpp_src = (orig_root / "gpr" / "capi" / "gpr_optim.hpp").read_text(
            encoding="utf-8"
        )
        maj, min_ = spec["abi"]
        stale_hpp = hpp_src.replace(
            f"(ABI {maj}.{min_})", f"(ABI {maj}.{max(0, min_ - 1)})"
        )
        assert stale_hpp != hpp_src
        (fake_root / "gpr" / "capi" / "gpr_optim.hpp").write_text(
            stale_hpp, encoding="utf-8"
        )
        (fake_root / "include" / "gpr_optim" / "CapiWrapper.h").write_text(
            (orig_root / "include" / "gpr_optim" / "CapiWrapper.h").read_text(
                encoding="utf-8"
            ),
            encoding="utf-8",
        )

        mod.ROOT = fake_root
        res = mod.check_cpp_wrapper(spec)
        assert res["ok"] is False
        assert any("gpr_optim.hpp" in err for err in res["errors"])
    finally:
        mod.ROOT = orig_root
