#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Machine-checked parity table for all language bindings against gpr_optim_c.h.

Parses gpr/capi/gpr_optim_c.h directly for:
  - ABI version (GPR_C_ABI_MAJOR, GPR_C_ABI_MINOR)
  - Exported C functions (gpr_*)
  - Enumerations and enumerator values (GPR_*)
  - Struct definitions and field lists (gpr_*_t)

Verifies each binding (C++ wrapper, Fortran module, Rust crate, R package,
Julia package, and Python _core.cpp / package) exposes every symbol, enum
value, and struct field, failing with nonzero exit status on any drift.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "gpr" / "capi" / "gpr_optim_c.h"
SYMBOLS = ROOT / "abi" / "gpr_optim_c.symbols"


def parse_c_header(path: Path = HEADER) -> dict:
    text = path.read_text(encoding="utf-8")
    nc = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    nc = re.sub(r"//[^\n]*", "", nc)

    maj_m = re.search(r"#define\s+GPR_C_ABI_MAJOR\s+(\d+)", nc)
    min_m = re.search(r"#define\s+GPR_C_ABI_MINOR\s+(\d+)", nc)
    if not maj_m or not min_m:
        raise RuntimeError("Missing GPR_C_ABI_MAJOR/MINOR in header")
    abi = (int(maj_m.group(1)), int(min_m.group(1)))

    enums: dict[str, list[tuple[str, int]]] = {}
    for m in re.finditer(
        r"(?:typedef\s+)?enum\s*\{([^}]*)\}\s*(\w+)?\s*;", nc, re.DOTALL
    ):
        body, name = m.group(1), m.group(2) or "gpr_status_t"
        items: list[tuple[str, int]] = []
        val = 0
        for part in body.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                k, v = [x.strip() for x in part.split("=", 1)]
                val = int(v, 0)
            else:
                k = part
            items.append((k, val))
            val += 1
        enums[name] = items

    structs: dict[str, list[str]] = {}
    for m in re.finditer(
        r"typedef\s+struct(?:\s+\w+)?\s*\{([^}]*)\}\s*(\w+)\s*;", nc, re.DOTALL
    ):
        body, name = m.group(1), m.group(2)
        fields: list[str] = []
        for stmt in body.split(";"):
            stmt = stmt.strip()
            if not stmt:
                continue
            fm = re.search(r"(\w+)(?:\[\d+\])?$", stmt)
            if fm:
                fields.append(fm.group(1))
        structs[name] = fields

    funcs = sorted(
        set(
            re.findall(
                r"^(?:const\s+)?[A-Za-z_][\w\s\*]*?\b(gpr_\w+)\s*\(",
                nc,
                re.MULTILINE,
            )
        )
    )

    return {
        "abi": abi,
        "enums": enums,
        "structs": structs,
        "functions": funcs,
    }


def check_symbols_file(spec: dict) -> list[str]:
    lines = [
        line.strip()
        for line in SYMBOLS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    m = re.fullmatch(r"abi\s+(\d+)\.(\d+)", lines[0])
    if not m:
        return [f"invalid abi header line in {SYMBOLS}"]
    errors = []
    rec_abi = (int(m.group(1)), int(m.group(2)))
    if rec_abi != spec["abi"]:
        errors.append(f"abi mismatch: symbols={rec_abi}, header={spec['abi']}")
    listed = set(lines[1:])
    declared = set(spec["functions"])
    for fn in sorted(declared - listed):
        errors.append(f"missing in abi/gpr_optim_c.symbols: {fn}")
    for fn in sorted(listed - declared):
        errors.append(f"extra in abi/gpr_optim_c.symbols: {fn}")
    return errors


def check_cpp_wrapper(spec: dict) -> dict:
    hpp_path = ROOT / "gpr" / "capi" / "gpr_optim.hpp"
    fwd_path = ROOT / "include" / "gpr_optim" / "CapiWrapper.h"
    errors = []
    if not hpp_path.is_file():
        return {"ok": False, "errors": [f"missing {hpp_path}"]}
    if not fwd_path.is_file():
        errors.append(f"missing forwarding header {fwd_path}")
    hpp = hpp_path.read_text(encoding="utf-8")

    if "GPR_C_ABI_MAJOR" not in hpp or "GPR_C_ABI_MINOR" not in hpp:
        errors.append("missing ABI version constants")

    missing_funcs = [
        fn
        for fn in spec["functions"]
        if not re.search(rf"\b{re.escape(fn)}\s*\(", hpp)
    ]
    for fn in missing_funcs:
        errors.append(f"cpp: missing function {fn}")

    missing_enums = [
        k
        for items in spec["enums"].values()
        for k, _ in items
        if not re.search(rf"\b{re.escape(k)}\b", hpp)
    ]
    for k in missing_enums:
        errors.append(f"cpp: missing enum value {k}")

    missing_structs = [
        st
        for st in spec["structs"]
        if not re.search(rf"\b{re.escape(st)}\b", hpp)
    ]
    for st in missing_structs:
        errors.append(f"cpp: missing struct {st}")

    return {
        "ok": not errors,
        "functions": f"{len(spec['functions']) - len(missing_funcs)}/{len(spec['functions'])}",
        "enums": f"{sum(len(v) for v in spec['enums'].values()) - len(missing_enums)}/{sum(len(v) for v in spec['enums'].values())}",
        "structs": f"{len(spec['structs']) - len(missing_structs)}/{len(spec['structs'])}",
        "errors": errors,
    }


def check_fortran(spec: dict) -> dict:
    f90_path = ROOT / "fortran" / "gpr_optim.f90"
    raw = f90_path.read_text(encoding="utf-8")
    joined = re.sub(r"&\s*\n\s*", " ", raw)
    errors = []

    maj = re.search(r"GPR_C_ABI_MAJOR\s*=\s*(\d+)", joined)
    min_ = re.search(r"GPR_C_ABI_MINOR\s*=\s*(\d+)", joined)
    if not maj or not min_ or (int(maj.group(1)), int(min_.group(1))) != spec["abi"]:
        errors.append(
            f"ABI version mismatch in fortran/gpr_optim.f90 (expected {spec['abi']})"
        )

    bound_funcs = set(
        re.findall(
            r"bind\s*\(\s*C\s*,\s*name\s*=\s*['\"](gpr_\w+)['\"]\s*\)",
            joined,
            re.IGNORECASE,
        )
    )
    missing_funcs = [fn for fn in spec["functions"] if fn not in bound_funcs]
    for fn in missing_funcs:
        errors.append(f"fortran: missing bind(C) function {fn}")

    f_consts = {
        m.group(1): int(m.group(2))
        for m in re.finditer(
            r"integer\(c_int\)\s*,\s*parameter\s*,\s*public\s*::\s*(GPR_\w+)\s*=\s*(-?\d+)",
            joined,
        )
    }
    missing_enums = []
    for items in spec["enums"].values():
        for k, val in items:
            if k not in f_consts or f_consts[k] != val:
                missing_enums.append(k)
                errors.append(
                    f"fortran: missing/mismatched enum value {k} (expected {val}, got {f_consts.get(k)})"
                )

    # Parse bind(C) derived types
    f_types: dict[str, list[str]] = {}
    for m in re.finditer(
        r"type\s*,\s*public\s*,\s*bind\s*\(\s*C\s*\)\s*::\s*(\w+)(.*?)end\s+type",
        joined,
        re.DOTALL | re.IGNORECASE,
    ):
        tname, body = m.group(1), m.group(2)
        fields = []
        for line in body.splitlines():
            line = line.split("!", 1)[0].strip()
            if "::" not in line:
                continue
            rhs = line.split("::", 1)[1].strip()
            fname = re.match(r"(\w+)", rhs)
            if fname:
                fields.append(fname.group(1))
        f_types[tname] = fields

    struct_map = {
        "gpr_atoms_config_t": "AtomsDescriptor",
        "gpr_model_config_t": "ModelConfig",
        "gpr_dimer_config_t": "DimerConfig",
        "gpr_neb_config_t": "NEBConfig",
        "gpr_local_band_config_t": "LocalBandConfig",
        "gpr_periodic_band_config_t": "PeriodicBandConfig",
        "gpr_minimize_config_t": "MinimizeConfig",
        "gpr_rff_selection_t": "RFFSelection",
        "gpr_dimer_report_t": "DimerReport",
        "gpr_neb_report_t": "NEBReport",
        "gpr_ocineb_config_t": "OCINEBConfig",
        "gpr_lj_params_t": "LJParams",
    }
    matched_fields = 0
    total_fields = sum(len(v) for v in spec["structs"].values())
    for c_name, expected in spec["structs"].items():
        f_name = struct_map.get(c_name)
        if not f_name or f_name not in f_types:
            errors.append(f"fortran: missing struct {c_name}")
            continue
        got = f_types[f_name]
        if got != expected:
            for fld in expected:
                if fld not in got:
                    errors.append(f"fortran: missing struct field {c_name}.{fld} in {f_name}")
            if not any(fld not in got for fld in expected):
                errors.append(f"fortran: struct {c_name} -> {f_name} field order mismatch: {got} != {expected}")
        else:
            matched_fields += len(expected)

    return {
        "ok": not errors,
        "functions": f"{len(spec['functions']) - len(missing_funcs)}/{len(spec['functions'])}",
        "enums": f"{sum(len(v) for v in spec['enums'].values()) - len(missing_enums)}/{sum(len(v) for v in spec['enums'].values())}",
        "structs": f"{matched_fields}/{total_fields} fields",
        "errors": errors,
    }


def check_rust(spec: dict) -> dict:
    build_rs = (ROOT / "rust" / "gpr_optim-sys" / "build.rs").read_text(encoding="utf-8")
    safe_rs = (ROOT / "rust" / "gpr_optim-sys" / "src" / "safe.rs").read_text(encoding="utf-8")
    lib_rs = (ROOT / "rust" / "gpr_optim-sys" / "src" / "lib.rs").read_text(encoding="utf-8")
    errors = []

    for pat in ('allowlist_function("gpr_.*")', 'allowlist_type("gpr_.*")', 'allowlist_var("GPR_.*")'):
        if pat not in build_rs:
            errors.append(f"build.rs missing bindgen rule: {pat}")
    if "pub mod safe;" not in lib_rs:
        errors.append("lib.rs does not export safe module")

    missing_funcs = [
        fn
        for fn in spec["functions"]
        if not re.search(rf"\braw::{re.escape(fn)}\b", safe_rs)
    ]
    for fn in missing_funcs:
        errors.append(f"rust: missing safe.rs wrapper for function {fn}")

    # bindgen generates all GPR_* constants & gpr_*_t struct fields directly from gpr_optim_c.h;
    # also check safe.rs references the key ABI types and constants.
    for req in ("GPR_C_ABI_MAJOR", "GPR_C_ABI_MINOR", "gpr_rff_selection_t", "gpr_dimer_report_t", "gpr_neb_report_t"):
        if req not in safe_rs:
            errors.append(f"rust: safe.rs missing reference to {req}")

    return {
        "ok": not errors,
        "functions": f"{len(spec['functions']) - len(missing_funcs)}/{len(spec['functions'])}",
        "enums": f"{sum(len(v) for v in spec['enums'].values())}/{sum(len(v) for v in spec['enums'].values())} (bindgen)",
        "structs": f"{sum(len(v) for v in spec['structs'].values())}/{sum(len(v) for v in spec['structs'].values())} fields (bindgen)",
        "errors": errors,
    }


def check_r(spec: dict) -> dict:
    r_c = (ROOT / "r" / "gpridge" / "src" / "gpridge.c").read_text(encoding="utf-8")
    r_r = (ROOT / "r" / "gpridge" / "R" / "gpridge.R").read_text(encoding="utf-8")
    errors = []

    bound_funcs = set(re.findall(r"\b(gpr_\w+)\s*\(", r_c)) & set(spec["functions"])
    missing_funcs = [fn for fn in spec["functions"] if fn not in bound_funcs]
    for fn in missing_funcs:
        errors.append(f"r: missing function {fn} in gpridge.c")

    r_consts = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"\b(GPR_\w+)\s*=\s*(-?\d+)L\b", r_r)
    }
    if (r_consts.get("GPR_C_ABI_MAJOR"), r_consts.get("GPR_C_ABI_MINOR")) != spec["abi"]:
        errors.append(f"r: ABI mismatch in gpridge.R: {(r_consts.get('GPR_C_ABI_MAJOR'), r_consts.get('GPR_C_ABI_MINOR'))} != {spec['abi']}")

    missing_enums = []
    for items in spec["enums"].values():
        for k, val in items:
            if k not in r_consts or r_consts[k] != val:
                missing_enums.append(k)
                errors.append(f"r: missing/mismatched enum value {k} (expected {val}, got {r_consts.get(k)})")

    # Verify every C struct field appears in gpridge.c
    missing_fields = []
    total_fields = 0
    for st, fields in spec["structs"].items():
        for fld in fields:
            total_fields += 1
            if not re.search(rf'(?:->|\.|"){re.escape(fld)}(?:"|\b)', r_c):
                missing_fields.append(f"{st}.{fld}")
                errors.append(f"r: missing struct field {st}.{fld} in gpridge.c")

    return {
        "ok": not errors,
        "functions": f"{len(spec['functions']) - len(missing_funcs)}/{len(spec['functions'])}",
        "enums": f"{sum(len(v) for v in spec['enums'].values()) - len(missing_enums)}/{sum(len(v) for v in spec['enums'].values())}",
        "structs": f"{total_fields - len(missing_fields)}/{total_fields} fields",
        "errors": errors,
    }


def check_julia(spec: dict) -> dict:
    jl_c = (ROOT / "julia" / "GPRidge.jl" / "src" / "capi.jl").read_text(encoding="utf-8")
    jl_t = (ROOT / "julia" / "GPRidge.jl" / "src" / "types.jl").read_text(encoding="utf-8")
    errors = []

    maj = re.search(r"const\s+GPR_C_ABI_MAJOR\s*=\s*(\d+)", jl_c)
    min_ = re.search(r"const\s+GPR_C_ABI_MINOR\s*=\s*(\d+)", jl_c)
    if not maj or not min_ or (int(maj.group(1)), int(min_.group(1))) != spec["abi"]:
        errors.append(f"ABI version mismatch in capi.jl (expected {spec['abi']})")

    bound_funcs = set(re.findall(r":(gpr_\w+)", jl_c)) & set(spec["functions"])
    missing_funcs = [fn for fn in spec["functions"] if fn not in bound_funcs]
    for fn in missing_funcs:
        errors.append(f"julia: missing ccall function {fn}")

    jl_consts: dict[str, int] = {}
    for m in re.finditer(r"const\s+(\w+)\s*=\s*(?:Cint\((-?\d+)\)|(\w+))", jl_c):
        name = m.group(1)
        if m.group(2) is not None:
            jl_consts[name] = int(m.group(2))
        elif m.group(3) in jl_consts:
            jl_consts[name] = jl_consts[m.group(3)]

    missing_enums = []
    for items in spec["enums"].values():
        for k, val in items:
            if k not in jl_consts or jl_consts[k] != val:
                missing_enums.append(k)
                errors.append(f"julia: missing/mismatched enum value {k} (expected {val}, got {jl_consts.get(k)})")

    jl_structs: dict[str, list[str]] = {}
    for m in re.finditer(r"struct\s+(\w+)\s*\n(.*?)end", jl_t, re.DOTALL):
        sname, body = m.group(1), m.group(2)
        fields = []
        for line in body.splitlines():
            line = line.split("#", 1)[0].strip()
            if "::" in line:
                fields.append(line.split("::", 1)[0].strip())
        jl_structs[sname] = fields

    struct_map = {
        "gpr_atoms_config_t": "AtomsConfig",
        "gpr_model_config_t": "ModelConfig",
        "gpr_dimer_config_t": "DimerConfig",
        "gpr_neb_config_t": "NebConfig",
        "gpr_local_band_config_t": "LocalBandConfig",
        "gpr_periodic_band_config_t": "PeriodicBandConfig",
        "gpr_minimize_config_t": "MinimizeConfig",
        "gpr_rff_selection_t": "RffSelection",
        "gpr_dimer_report_t": "DimerReport",
        "gpr_neb_report_t": "NebReport",
        "gpr_ocineb_config_t": "OciNebConfig",
        "gpr_lj_params_t": "LjParams",
    }
    matched_fields = 0
    total_fields = sum(len(v) for v in spec["structs"].values())
    for c_name, expected in spec["structs"].items():
        j_name = struct_map.get(c_name)
        if not j_name or j_name not in jl_structs:
            errors.append(f"julia: missing struct {c_name}")
            continue
        got = jl_structs[j_name]
        if got != expected:
            for fld in expected:
                if fld not in got:
                    errors.append(f"julia: missing struct field {c_name}.{fld} in {j_name}")
            if not any(fld not in got for fld in expected):
                errors.append(f"julia: struct {c_name} -> {j_name} field order mismatch: {got} != {expected}")
        else:
            matched_fields += len(expected)

    return {
        "ok": not errors,
        "functions": f"{len(spec['functions']) - len(missing_funcs)}/{len(spec['functions'])}",
        "enums": f"{sum(len(v) for v in spec['enums'].values()) - len(missing_enums)}/{sum(len(v) for v in spec['enums'].values())}",
        "structs": f"{matched_fields}/{total_fields} fields",
        "errors": errors,
    }


def check_python(spec: dict) -> dict:
    core_cpp = (ROOT / "python" / "gpr_optim" / "_core.cpp").read_text(encoding="utf-8")
    core_pyi = (ROOT / "python" / "gpr_optim" / "_core.pyi").read_text(encoding="utf-8")
    errors_py = (ROOT / "python" / "gpr_optim" / "errors.py").read_text(encoding="utf-8")
    model_py = (ROOT / "python" / "gpr_optim" / "gp" / "_model.py").read_text(encoding="utf-8")
    dimer_py = (ROOT / "python" / "gpr_optim" / "dimer" / "_driver.py").read_text(encoding="utf-8")
    neb_py = (ROOT / "python" / "gpr_optim" / "neb" / "_driver.py").read_text(encoding="utf-8")
    session_py = (ROOT / "python" / "gpr_optim" / "session.py").read_text(encoding="utf-8")
    local_py = (ROOT / "python" / "gpr_optim" / "neb" / "_local.py").read_text(encoding="utf-8")
    api_py = (ROOT / "python" / "gpr_optim" / "_api.py").read_text(encoding="utf-8")
    corpus = "\n".join(
        [core_cpp, core_pyi, errors_py, model_py, dimer_py, neb_py, session_py, local_py, api_py]
    )
    errors = []

    # Map C API function groups to their Python _core / package counterparts.
    py_func_tokens: dict[str, str] = {
        "gpr_version": "__version__",
        "gpr_version_components": "version_components",
        "gpr_abi_version": "abi_version",
        "gpr_abi_check": "check_abi",
        "gpr_last_error": "GPRidgeError",
        "gpr_last_error_message": "GPRidgeError",
        "gpr_last_error_copy": "GPRidgeError",
        "gpr_last_status": "GPRidgeError",
        "gpr_status_name": "status_name",
        "gpr_backend_name": "backend_name",
        "gpr_backend_requires_mpi": "backend_requires_mpi",
        "gpr_mpi_initialized": "mpi_initialized",
        "gpr_mpi_world_rank": "mpi_world_rank",
        "gpr_mpi_world_size": "mpi_world_size",
        "gpr_omp_max_threads": "omp_max_threads",
        "gpr_set_linalg_mode": "set_linalg_mode",
        "gpr_linalg_mode": "linalg_mode",
        "gpr_set_linalg_threads": "set_linalg_threads",
        "gpr_set_library_serial": "set_library_serial",
        "gpr_set_training_product": "set_training_product",
        "gpr_training_product_configured": "training_product_configured",
        "gpr_check_model_package": "check_model_package",
        "gpr_train_phase_reset": "train_phase_reset",
        "gpr_train_phase_read": "train_phase_read",
        "gpr_train_phase_read_leaves": "train_phase_read_leaves",
        "gpr_atoms_config_defaults": "AtomsConfiguration",
        "gpr_atoms_simple": "AtomsConfiguration",
        "gpr_atoms_create": "initialize_atoms_config",
        "gpr_atoms_create_simple": "AtomsConfiguration",
        "gpr_atoms_destroy": "AtomsConfiguration",
        "gpr_atoms_n_moving": "count_moving_atoms",
        "gpr_atoms_n_pairtypes": "AtomsConfiguration",
        "gpr_model_config_defaults": "default_gpr_parameters",
        "gpr_model_create": "GaussianProcessRegression",
        "gpr_model_destroy": "GaussianProcessRegression",
        "gpr_model_type": "StudentTProcessRegression",
        "gpr_model_init": "initialize",
        "gpr_model_train": "optimize",
        "gpr_model_train_checked": "optimize",
        "gpr_model_update": "optimize",
        "gpr_model_update_checked": "optimize",
        "gpr_model_predict": "predict",
        "gpr_model_predict_checked": "predict",
        "gpr_model_predict_variance": "predict_variance",
        "gpr_model_predict_variance_checked": "predict_variance",
        "gpr_model_predict_full": "predict_with_uncertainty",
        "gpr_model_predict_full_checked": "predict_with_uncertainty",
        "gpr_model_predict_batch": "predict",
        "gpr_model_predict_batch_checked": "predict",
        "gpr_model_predict_hessian": "predict_hessian",
        "gpr_model_predict_hessian_action": "predict_hessian_action",
        "gpr_model_predict_hessian_action_checked": "predict_hessian_action",
        "gpr_model_prediction_supported": "prediction_supported",
        "gpr_model_prediction_supported_checked": "prediction_supported",
        "gpr_model_prediction_factors": "prediction_factors",
        "gpr_model_fit_iterations": "fit_iterations",
        "gpr_model_fit_stop_reason": "fit_stop_reason",
        "gpr_model_n_lengthscales": "n_lengthscales",
        "gpr_model_get_lengthscales": "get_length_scales",
        "gpr_model_set_lengthscales": "set_length_scales",
        "gpr_model_get_magn_sigma2": "get_magn_sigma2",
        "gpr_model_set_magn_sigma2": "set_magn_sigma2",
        "gpr_model_get_sigma2": "get_sigma2",
        "gpr_model_set_sigma2": "set_sigma2",
        "gpr_model_set_rff_features": "set_rff_features_requested",
        "gpr_model_get_rff_selection": "rff_feature_selection",
        "gpr_model_get_jitter": "get_jitter",
        "gpr_model_n_observations": "n_observations",
        "gpr_model_get_alpha": "get_alpha",
        "gpr_model_tp_prefactor": "get_tp_prefactor",
        "gpr_potential_from_force": "PotentialWrapper",
        "gpr_potential_from_force_with_uncertainty": "from_rgpot",
        "gpr_potential_destroy": "PotentialWrapper",
        "gpr_potential_force": "force",
        "gpr_potential_force_with_uncertainty": "force_with_uncertainty",
        "gpr_dimer_config_defaults": "canonical_dimer_parameters",
        "gpr_dimer_search": "AtomicDimer",
        "gpr_dimer_search_potential": "AtomicDimer",
        "gpr_dimer_search_report": "get_termination_reason",
        "gpr_neb_config_defaults": "GPNEBConfig",
        "gpr_local_band_config_defaults": "GPLocalBand",
        "gpr_periodic_band_config_defaults": "periodic_band_defaults",
        "gpr_neb_request_index_certificate": "force_stop_certificate",
        "gpr_neb_search": "gp_neb",
        "gpr_neb_search_potential": "gp_neb",
        "gpr_neb_search_gp": "gp_neb",
        "gpr_neb_search_gp_potential": "gp_neb",
        "gpr_neb_search_local": "search_local",
        "gpr_neb_search_local_potential": "GPLocalBand",
        "gpr_neb_search_periodic": "GPLocalBand",
        "gpr_neb_search_periodic_potential": "GPLocalBand",
        "gpr_ocineb_config_defaults": "OCINEBConfig",
        "gpr_ocineb_search": "run_ocineb",
        "gpr_neb_result_converged": "GPNEBResult",
        "gpr_neb_result_convergence_status": "convergence_status",
        "gpr_neb_result_oracle_calls": "oracle_calls",
        "gpr_neb_result_outer_iterations": "outer_iterations",
        "gpr_neb_result_barrier": "barrier_energy",
        "gpr_neb_result_max_energy_image": "max_energy_image",
        "gpr_neb_result_n_images": "num_images",
        "gpr_neb_result_image_positions": "image_positions",
        "gpr_neb_result_image_energy": "image_energies",
        "gpr_neb_result_all_energies": "image_energies",
        "gpr_neb_result_destroy": "GPNEBResult",
        "gpr_neb_result_report": "GPNEBResult",
        "gpr_minimize_config_defaults": "MinimizationConfig",
        "gpr_minimize": "gp_minimize",
        "gpr_potential_lj": "potential_lj",
        "gpr_potential_muller_brown": "potential_muller_brown",
        "gpr_potential_leps": "potential_leps",
        "gpr_oracle_lj": "potential_lj",
        "gpr_oracle_muller_brown": "potential_muller_brown",
        "gpr_oracle_leps": "potential_leps",
    }
    missing_funcs = []
    for fn in spec["functions"]:
        tok = py_func_tokens.get(fn)
        if tok is None or not re.search(rf"\b{re.escape(tok)}\b", corpus):
            missing_funcs.append(fn)
            errors.append(f"python: missing function {fn} (mapped token={tok!r})")

    # Enum value mappings in Python
    py_enum_tokens: dict[str, str] = {
        "GPR_SUCCESS": "GPR_SUCCESS",
        "GPR_ERR_NULL_HANDLE": "NullHandleError",
        "GPR_ERR_INVALID_ARG": "InvalidArgumentError",
        "GPR_ERR_NOT_TRAINED": "NotTrainedError",
        "GPR_ERR_ALLOC": "AllocationError",
        "GPR_ERR_CHOLESKY": "CholeskyError",
        "GPR_ERR_OPTIMIZER": "OptimizerError",
        "GPR_ERR_NOT_CONVERGED": "NotConvergedError",
        "GPR_ERR_SIZE_LIMIT": "SizeLimitError",
        "GPR_ERR_ORACLE": "OracleError",
        "GPR_ERR_UNSUPPORTED": "UnsupportedError",
        "GPR_ERR_ABI": "ABIError",
        "GPR_ERR_INTERNAL": "InternalError",
        "GPR_OPT_SCG": "SCG_opt",
        "GPR_OPT_FACTORIZED": "OptimizationAlgorithms",
        "GPR_NEB_STANDARD": "Standard",
        "GPR_NEB_AIE": "AIE",
        "GPR_NEB_OIE": "OIE",
        "GPR_NEB_GP_AIE": "GP_AIE",
        "GPR_NEB_GP_OIE": "GP_OIE",
        "GPR_NEB_GP_LOCAL": "GP_LOCAL",
        "GPR_ACQ_MAX_VARIANCE": "MaxVariance",
        "GPR_ACQ_MAX_FORCE": "MaxForce",
        "GPR_ACQ_UCB": "UCB",
        "GPR_ACQ_THOMPSON": "ThompsonSampling",
        "GPR_ACQ_IMSPE": "IMSPE",
        "GPR_ACQ_EI": "ExpectedImprovement",
        "GPR_ACQ_PRIORITY_CASCADE": "PriorityCascade",
        "GPR_ACQ_TPE": "TPE",
        "GPR_ACQ_PSBAX": "PSBAX",
        "GPR_NORM_L2": "L2",
        "GPR_NORM_LINF": "LINF",
        "GPR_NORM_MAX_ATOM": "MAX_FORCE_ON_ATOM",
        "GPR_DIST_MAX_1D_LOG": "MAX_1D_LOG",
        "GPR_DIST_RMSD": "RMSD",
        "GPR_DIST_EMD": "EMD",
        "GPR_MODEL_GP": "GaussianProcessRegression",
        "GPR_MODEL_TP": "StudentTProcessRegression",
        "GPR_UQ_MAP": "MAP",
        "GPR_UQ_BMA": "BMA",
        "GPR_UQ_LAPLACE": "LAPLACE",
        "GPR_UQ_EB": "EB",
        "GPR_UQ_SVGD": "SVGD",
        "GPR_UQ_LAPLACE_SLICE": "LAPLACE_SLICE",
        "GPR_HOPT_SCG": "SCG",
        "GPR_HOPT_INLA": "INLA",
        "GPR_HOBJ_NLML": "NLML",
        "GPR_HOBJ_LOO": "LOO",
        "GPR_PERIODIC_BAND_LINEAR": "linear",
        "GPR_PERIODIC_BAND_IDPP": "idpp",
        "GPR_PERIODIC_BAND_SIDPP": "sidpp",
        "GPR_DIMER_STOP_UNSPECIFIED": "unspecified",
        "GPR_DIMER_STOP_FORCE_CONVERGED": "force_converged",
        "GPR_DIMER_STOP_MEASURED_NON_DESCENT": "measured_non_descent",
        "GPR_DIMER_STOP_DEGENERATE_PROBE": "degenerate_probe",
        "GPR_DIMER_STOP_UNINFORMATIVE_ROTATION": "uninformative_rotation",
        "GPR_DIMER_STOP_ALIGNMENT_LOSS": "alignment_loss",
        "GPR_DIMER_STOP_ITERATION_BUDGET": "iteration_budget",
        "GPR_DIMER_STOP_INTERATOMIC_COLLAPSE": "interatomic_collapse",
        "GPR_DIMER_STOP_INVALID_ATOMS": "invalid_atoms_configuration",
        "GPR_DIMER_STOP_ORACLE_BUDGET": "oracle_budget",
        "GPR_DIMER_STOP_INVALID_PARAMETERS": "invalid_parameters",
        "GPR_DIMER_STOP_MEASURED_INDEX_ZERO": "measured_index_zero",
        "GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP": "uncertified_force_stop",
        "GPR_NEB_NOT_CONVERGED": "not_converged",
        "GPR_NEB_FORCE_TOLERANCE": "force_tolerance",
        "GPR_NEB_MODEL_NOISE_FLOOR": "model_noise_floor",
    }
    missing_enums = []
    for items in spec["enums"].values():
        for k, _ in items:
            tok = py_enum_tokens.get(k)
            if tok is None or not re.search(rf"\b{re.escape(tok)}\b", corpus):
                missing_enums.append(k)
                errors.append(f"python: missing enum value {k} (mapped token={tok!r})")

    # Verify RFFFeatureSelection, MinimizationConfig, GPNEBResult, OCINEBResult fields
    required_py_fields = [
        # gpr_rff_selection_t fields
        *(f for f in spec["structs"].get("gpr_rff_selection_t", []) if f != "automatic"),
        "rff_feature_selection_auto",
        # gpr_minimize_config_t fields
        *spec["structs"].get("gpr_minimize_config_t", []),
        # Certificate and conditioning fields on GPNEBResult / OCINEBResult / AtomicDimer
        "certified",
        "index",
        "n_certificate_calls",
        "reverse_barrier_energy",
        "stop_reason",
        "WallClockLimit",
        "wall_clock_limit",
        "uncertified_force_stop",
        "band_certificate_evaluated",
        "band_certificate_holds",
        "ci_index_evaluated",
        "ci_index_certified",
        "get_force_stop_certified",
        "get_force_stop_certificate_calls",
        "set_max_wall_seconds",
    ]
    for f in required_py_fields:
        if f not in corpus:
            errors.append(f"python: missing field {f}")

    return {
        "ok": not errors,
        "functions": f"{len(spec['functions']) - len(missing_funcs)}/{len(spec['functions'])}",
        "enums": f"{sum(len(v) for v in spec['enums'].values()) - len(missing_enums)}/{sum(len(v) for v in spec['enums'].values())}",
        "structs": "mapped (C++ classes + _core.pyi)",
        "errors": errors,
    }


def run_all(spec: dict | None = None) -> tuple[dict, int]:
    if spec is None:
        spec = parse_c_header()
    sym_errors = check_symbols_file(spec)
    results = {
        "cpp": check_cpp_wrapper(spec),
        "fortran": check_fortran(spec),
        "rust": check_rust(spec),
        "r": check_r(spec),
        "julia": check_julia(spec),
        "python": check_python(spec),
    }
    ok = (not sym_errors) and all(v["ok"] for v in results.values())
    payload = {
        "abi": f"{spec['abi'][0]}.{spec['abi'][1]}",
        "c_functions": len(spec["functions"]),
        "c_enum_values": sum(len(v) for v in spec["enums"].values()),
        "c_struct_fields": sum(len(v) for v in spec["structs"].values()),
        "symbols_errors": sym_errors,
        "bindings": results,
    }
    return payload, (0 if ok else 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", help="print JSON parity table")
    args = ap.parse_args(argv)
    payload, rc = run_all()
    if args.json:
        print(json.dumps(payload, indent=2))
        return rc
    print(
        f"C ABI {payload['abi']}: {payload['c_functions']} functions, "
        f"{payload['c_enum_values']} enum values, "
        f"{payload['c_struct_fields']} struct fields"
    )
    if payload["symbols_errors"]:
        for err in payload["symbols_errors"]:
            print(f"SYMBOLS ERROR: {err}", file=sys.stderr)
    for name, info in payload["bindings"].items():
        status = "OK" if info["ok"] else "FAIL"
        print(
            f"  [{status}] {name:8s} | funcs={info['functions']} | "
            f"enums={info['enums']} | structs={info['structs']}"
        )
        for err in info["errors"]:
            print(f"    ERROR ({name}): {err}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
