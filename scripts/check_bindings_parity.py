#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Machine-checked parity table for all language bindings against gpridge_c.h.

Parses gpr/capi/gpridge_c.h directly for:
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
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "gpr" / "capi" / "gpridge_c.h"
SYMBOLS = ROOT / "abi" / "gpridge_c.symbols"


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
        errors.append(f"missing in abi/gpridge_c.symbols: {fn}")
    for fn in sorted(listed - declared):
        errors.append(f"extra in abi/gpridge_c.symbols: {fn}")
    return errors


def check_cpp_wrapper(spec: dict) -> dict:
    hpp_path = ROOT / "gpr" / "capi" / "gpridge.hpp"
    fwd_path = ROOT / "include" / "gpridge" / "CapiWrapper.h"
    errors = []
    if not hpp_path.is_file():
        return {"ok": False, "errors": [f"missing {hpp_path}"]}
    if not fwd_path.is_file():
        errors.append(f"missing forwarding header {fwd_path}")
    hpp = hpp_path.read_text(encoding="utf-8")

    if "GPR_C_ABI_MAJOR" not in hpp or "GPR_C_ABI_MINOR" not in hpp:
        errors.append("missing ABI version constants")

    missing_funcs = [
        fn for fn in spec["functions"] if not re.search(rf"\b{re.escape(fn)}\s*\(", hpp)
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
        st for st in spec["structs"] if not re.search(rf"\b{re.escape(st)}\b", hpp)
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
    f90_path = ROOT / "fortran" / "gpridge.f90"
    raw = f90_path.read_text(encoding="utf-8")
    joined = re.sub(r"&\s*\n\s*", " ", raw)
    errors = []

    maj = re.search(r"GPR_C_ABI_MAJOR\s*=\s*(\d+)", joined)
    min_ = re.search(r"GPR_C_ABI_MINOR\s*=\s*(\d+)", joined)
    if not maj or not min_ or (int(maj.group(1)), int(min_.group(1))) != spec["abi"]:
        errors.append(
            f"ABI version mismatch in fortran/gpridge.f90 (expected {spec['abi']})"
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
        "gpr_marginal_likelihood_report_t": "MarginalLikelihoodReport",
        "gpr_calibration_report_t": "CalibrationReport",
        "gpr_dimer_config_t": "DimerConfig",
        "gpr_neb_config_t": "NEBConfig",
        "gpr_local_band_config_t": "LocalBandConfig",
        "gpr_periodic_band_config_t": "PeriodicBandConfig",
        "gpr_minimize_config_t": "MinimizeConfig",
        "gpr_rff_selection_t": "RFFSelection",
        "gpr_noise_floor_report_t": "NoiseFloorReport",
        "gpr_dimer_report_t": "DimerReport",
        "gpr_training_config_t": "TrainingConfig",
        "gpr_neb_report_t": "NEBReport",
        "gpr_ocineb_config_t": "OCINEBConfig",
        "gpr_lj_params_t": "LJParams",
        "gpr_bq_config_t": "BQConfig",
        "gpr_bq_integral_report_t": "BQIntegralReport",
        "gpr_bq_uncertainty_t": "BQUncertainty",
        "gpr_bq_loo_report_t": "BQLooReport",
        "gpr_bq_fit_report_t": "BQFitReport",
        "gpr_derivative_options_t": "DerivativeOptions",
        "gpr_derivative_report_t": "DerivativeReport",
        "gpr_htst_options_t": "HTSTOptions",
        "gpr_htst_half_t": "HTSTHalf",
        "gpr_fes_config_t": "FESConfig",
        "gpr_fes_rate_config_t": "FESRateConfig",
        "gpr_fes_rate_report_t": "FESRateReport",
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
                    errors.append(
                        f"fortran: missing struct field {c_name}.{fld} in {f_name}"
                    )
            if not any(fld not in got for fld in expected):
                errors.append(
                    f"fortran: struct {c_name} -> {f_name} field order mismatch: {got} != {expected}"
                )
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
    build_rs = (ROOT / "rust" / "gpridge-sys" / "build.rs").read_text(encoding="utf-8")
    safe_rs = (ROOT / "rust" / "gpridge-sys" / "src" / "safe.rs").read_text(
        encoding="utf-8"
    )
    lib_rs = (ROOT / "rust" / "gpridge-sys" / "src" / "lib.rs").read_text(
        encoding="utf-8"
    )
    errors = []

    for pat in (
        'allowlist_function("gpr_.*")',
        'allowlist_type("gpr_.*")',
        'allowlist_var("GPR_.*")',
    ):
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

    # bindgen generates all GPR_* constants & gpr_*_t struct fields directly from gpridge_c.h;
    # also check safe.rs references the key ABI types and constants.
    for req in (
        "GPR_C_ABI_MAJOR",
        "GPR_C_ABI_MINOR",
        "gpr_rff_selection_t",
        "gpr_dimer_report_t",
        "gpr_neb_report_t",
    ):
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
    if (r_consts.get("GPR_C_ABI_MAJOR"), r_consts.get("GPR_C_ABI_MINOR")) != spec[
        "abi"
    ]:
        errors.append(
            f"r: ABI mismatch in gpridge.R: {(r_consts.get('GPR_C_ABI_MAJOR'), r_consts.get('GPR_C_ABI_MINOR'))} != {spec['abi']}"
        )

    missing_enums = []
    for items in spec["enums"].values():
        for k, val in items:
            if k not in r_consts or r_consts[k] != val:
                missing_enums.append(k)
                errors.append(
                    f"r: missing/mismatched enum value {k} (expected {val}, got {r_consts.get(k)})"
                )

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


def julia_struct_fields(text: str) -> dict[str, list[str]]:
    """Field names of every top-level Julia struct, in declaration order."""
    structs: dict[str, list[str]] = {}
    for m in re.finditer(
        r"struct\s+(\w+)\s*\n(.*?)^end\b", text, re.DOTALL | re.MULTILINE
    ):
        fields = []
        for line in m.group(2).splitlines():
            line = line.split("#", 1)[0].strip()
            if "::" in line:
                fields.append(line.split("::", 1)[0].strip())
        structs[m.group(1)] = fields
    return structs


def check_julia(spec: dict) -> dict:
    jl_c = (ROOT / "julia" / "GPRidge.jl" / "src" / "capi.jl").read_text(
        encoding="utf-8"
    )
    jl_t = (ROOT / "julia" / "GPRidge.jl" / "src" / "types.jl").read_text(
        encoding="utf-8"
    )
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
                errors.append(
                    f"julia: missing/mismatched enum value {k} (expected {val}, got {jl_consts.get(k)})"
                )

    jl_structs = julia_struct_fields(jl_t)

    struct_map = {
        "gpr_atoms_config_t": "AtomsConfig",
        "gpr_model_config_t": "ModelConfig",
        "gpr_marginal_likelihood_report_t": "MarginalLikelihoodReport",
        "gpr_calibration_report_t": "CalibrationReport",
        "gpr_dimer_config_t": "DimerConfig",
        "gpr_neb_config_t": "NebConfig",
        "gpr_local_band_config_t": "LocalBandConfig",
        "gpr_periodic_band_config_t": "PeriodicBandConfig",
        "gpr_minimize_config_t": "MinimizeConfig",
        "gpr_rff_selection_t": "RffSelection",
        "gpr_noise_floor_report_t": "NoiseFloorReport",
        "gpr_dimer_report_t": "DimerReport",
        "gpr_training_config_t": "TrainingConfig",
        "gpr_neb_report_t": "NebReport",
        "gpr_ocineb_config_t": "OciNebConfig",
        "gpr_lj_params_t": "LjParams",
        "gpr_bq_config_t": "BQConfig",
        "gpr_bq_integral_report_t": "BQIntegralReport",
        "gpr_bq_uncertainty_t": "BQUncertainty",
        "gpr_bq_loo_report_t": "BQLooReport",
        "gpr_bq_fit_report_t": "BQFitReport",
        "gpr_derivative_options_t": "DerivativeOptions",
        "gpr_derivative_report_t": "DerivativeReport",
        "gpr_htst_options_t": "HtstOptions",
        "gpr_htst_half_t": "HtstHalf",
        "gpr_fes_config_t": "FESConfig",
        "gpr_fes_rate_config_t": "FESRateConfig",
        "gpr_fes_rate_report_t": "FESRateReport",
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
                    errors.append(
                        f"julia: missing struct field {c_name}.{fld} in {j_name}"
                    )
            if not any(fld not in got for fld in expected):
                errors.append(
                    f"julia: struct {c_name} -> {j_name} field order mismatch: {got} != {expected}"
                )
        else:
            matched_fields += len(expected)

    return {
        "ok": not errors,
        "functions": f"{len(spec['functions']) - len(missing_funcs)}/{len(spec['functions'])}",
        "enums": f"{sum(len(v) for v in spec['enums'].values()) - len(missing_enums)}/{sum(len(v) for v in spec['enums'].values())}",
        "structs": f"{matched_fields}/{total_fields} fields",
        "errors": errors,
    }


def _py_parse_module(path: Path) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    funcs: dict[str, dict] = {}
    classes: dict[str, dict] = {}
    enums: dict[str, set[str]] = {}
    attrs: set[str] = set()
    all_names: set[str] = set()

    def _sig_info(fn: ast.FunctionDef) -> dict:
        args = [a.arg for a in fn.args.args if a.arg != "self" and a.arg != "cls"]
        kwonly = [a.arg for a in fn.args.kwonlyargs]
        ret = ast.unparse(fn.returns) if fn.returns is not None else ""
        return {
            "args": args,
            "kwonly": kwonly,
            "all_params": args + kwonly,
            "has_vararg": fn.args.vararg is not None,
            "has_kwarg": fn.args.kwarg is not None,
            "returns": ret,
        }

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            funcs[node.name] = _sig_info(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            attrs.add(node.target.id)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    attrs.add(tgt.id)
                    if tgt.id == "__all__" and isinstance(
                        node.value, (ast.List, ast.Tuple)
                    ):
                        for elt in node.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(
                                elt.value, str
                            ):
                                all_names.add(elt.value)
        elif isinstance(node, ast.ClassDef):
            bases = [ast.unparse(b) for b in node.bases]
            methods: dict[str, dict] = {}
            c_attrs: set[str] = set()
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    methods[item.name] = _sig_info(item)
                elif isinstance(item, ast.AnnAssign) and isinstance(
                    item.target, ast.Name
                ):
                    c_attrs.add(item.target.id)
                elif isinstance(item, ast.Assign):
                    for tgt in item.targets:
                        if isinstance(tgt, ast.Name):
                            c_attrs.add(tgt.id)
            if any("Enum" in b for b in bases):
                enums[node.name] = c_attrs
            classes[node.name] = {
                "bases": bases,
                "methods": methods,
                "attrs": c_attrs,
            }
    return {
        "funcs": funcs,
        "classes": classes,
        "enums": enums,
        "attrs": attrs,
        "all": all_names,
    }


def _extract_cpp_bindings(core_cpp: str) -> dict:
    """Extract nanobind class, enum, and module definitions from _core.cpp."""
    classes: dict[str, str] = {}
    enums: dict[str, set[str]] = {}
    mod_funcs: dict[str, str] = {}

    # Split class bindings: nb::class_<...>(m, "Name" ...) ... ;
    for m in re.finditer(
        r'nb::class_<[^>]+>\s*\(\s*m\s*,\s*"(\w+)"(.*?)\n\s*\)\s*;',
        core_cpp,
        re.DOTALL,
    ):
        pass
    # More robust: locate each `nb::class_<` or `nb::enum_<` or `m.def(` statement up to `;`
    # at statement end (`\n  ` or `\n` followed by `//` or `nb::` or `m.`).
    class_starts = [
        (m.start(), m.group(1))
        for m in re.finditer(r'nb::class_<[^>]+>\s*\(\s*m\s*,\s*"(\w+)"', core_cpp)
    ]
    for idx, (start, cname) in enumerate(class_starts):
        end = class_starts[idx + 1][0] if idx + 1 < len(class_starts) else len(core_cpp)
        # Bound at next top-level `m.def(` or `nb::enum_` if earlier
        sub = core_cpp[start:end]
        classes[cname] = sub

    for m in re.finditer(
        r'nb::enum_<[^>]+>\s*\(\s*m\s*,\s*"(\w+)"(.*?);',
        core_cpp,
        re.DOTALL,
    ):
        ename, body = m.group(1), m.group(2)
        vals = set(re.findall(r'\.value\(\s*"(\w+)"', body))
        enums[ename] = vals

    # Extract module-level `m.def("name", ...);` blocks
    def_starts = [
        (m.start(), m.group(1)) for m in re.finditer(r'\bm\.def\(\s*"(\w+)"', core_cpp)
    ]
    for idx, (start, fname) in enumerate(def_starts):
        end = def_starts[idx + 1][0] if idx + 1 < len(def_starts) else len(core_cpp)
        mod_funcs[fname] = core_cpp[start:end]

    return {
        "classes": classes,
        "enums": enums,
        "mod_funcs": mod_funcs,
    }


def _cpp_class_member_body(cls_block: str, member: str) -> str | None:
    pat = re.compile(
        rf'\.(?:def|def_static|def_prop_ro|def_prop_rw|def_ro|def_rw)\(\s*"{re.escape(member)}"'
    )
    m = pat.search(cls_block)
    if not m:
        return None
    start = m.start()
    nxt = re.search(
        r'\n\s*\.(?:def|def_static|def_prop_ro|def_prop_rw|def_ro|def_rw)\(\s*"|\n\s*;',
        cls_block[m.end() :],
    )
    end = m.end() + nxt.start() if nxt else len(cls_block)
    return cls_block[start:end]


def check_python(spec: dict) -> dict:
    core_cpp_path = ROOT / "python" / "gpridge" / "_core.cpp"
    core_pyi_path = ROOT / "python" / "gpridge" / "_core.pyi"
    errors_py_path = ROOT / "python" / "gpridge" / "errors.py"
    model_py_path = ROOT / "python" / "gpridge" / "gp" / "_model.py"
    dimer_py_path = ROOT / "python" / "gpridge" / "dimer" / "_driver.py"
    neb_py_path = ROOT / "python" / "gpridge" / "neb" / "_driver.py"
    session_py_path = ROOT / "python" / "gpridge" / "session.py"
    local_py_path = ROOT / "python" / "gpridge" / "neb" / "_local.py"
    api_py_path = ROOT / "python" / "gpridge" / "_api.py"
    init_py_path = ROOT / "python" / "gpridge" / "__init__.py"

    core_cpp = core_cpp_path.read_text(encoding="utf-8")
    pyi_ast = _py_parse_module(core_pyi_path)
    errors_ast = _py_parse_module(errors_py_path)
    model_ast = _py_parse_module(model_py_path)
    local_ast = _py_parse_module(local_py_path)
    api_ast = _py_parse_module(api_py_path)
    init_ast = _py_parse_module(init_py_path)
    dimer_ast = _py_parse_module(dimer_py_path)
    neb_ast = _py_parse_module(neb_py_path)
    session_ast = _py_parse_module(session_py_path)
    cpp_bindings = _extract_cpp_bindings(core_cpp)

    pkg_modules = {
        "errors": errors_ast,
        "gp": model_ast,
        "neb_local": local_ast,
        "neb_driver": neb_ast,
        "dimer": dimer_ast,
        "session": session_ast,
        "_api": api_ast,
        "__init__": init_ast,
    }
    errors: list[str] = []

    # 1. Verify every C function against explicit signature, status, and ownership contracts.
    # Contract tuple:
    #   (target_kind, owner, symbol_name, required_params, return_substr, required_cpp_statuses)
    # target_kind:
    #   "core_fn"  -> bound via m.def in _core.cpp AND defined in _core.pyi
    #   "core_cls" -> bound via nb::class_ in _core.cpp AND defined in _core.pyi
    #   "core_attr"-> attribute on _core module (e.g. __version__)
    #   "pkg_fn"   -> function in pkg_modules[owner]
    #   "pkg_cls"  -> method/attr on class in pkg_modules[owner]
    contracts: dict[
        str, tuple[str, str, str, tuple[str, ...], str, tuple[str, ...]]
    ] = {
        "gpr_version": ("core_attr", "_core", "__version__", (), "str", ()),
        "gpr_version_components": (
            "core_fn",
            "_core",
            "version_components",
            (),
            "tuple[int, int, int]",
            (),
        ),
        "gpr_abi_version": (
            "core_fn",
            "_core",
            "abi_version",
            (),
            "tuple[int, int]",
            (),
        ),
        "gpr_abi_check": ("core_fn", "_core", "check_abi", (), "None", ("ABIError",)),
        "gpr_last_error": ("pkg_cls", "errors", "GPRidgeError.status_name", (), "", ()),
        "gpr_last_error_message": (
            "pkg_cls",
            "errors",
            "GPRidgeError.status",
            (),
            "",
            (),
        ),
        "gpr_last_error_copy": (
            "pkg_fn",
            "errors",
            "error_for_status",
            ("status",),
            "type[GPRidgeError]",
            (),
        ),
        "gpr_last_status": ("pkg_cls", "errors", "GPRidgeError.status", (), "", ()),
        "gpr_status_name": ("core_fn", "_core", "status_name", ("status",), "str", ()),
        "gpr_backend_name": ("core_fn", "_core", "backend_name", (), "str", ()),
        "gpr_backend_requires_mpi": (
            "core_fn",
            "_core",
            "backend_requires_mpi",
            (),
            "bool",
            (),
        ),
        "gpr_mpi_initialized": ("core_fn", "_core", "mpi_initialized", (), "bool", ()),
        "gpr_mpi_world_rank": ("core_fn", "_core", "mpi_world_rank", (), "int", ()),
        "gpr_mpi_world_size": ("core_fn", "_core", "mpi_world_size", (), "int", ()),
        "gpr_omp_max_threads": ("core_fn", "_core", "omp_max_threads", (), "int", ()),
        "gpr_set_linalg_threads": (
            "core_fn",
            "_core",
            "set_linalg_threads",
            ("threads",),
            "None",
            ("InvalidArgumentError",),
        ),
        "gpr_set_training_product": (
            "core_fn",
            "_core",
            "set_training_product",
            ("spec",),
            "None",
            (),
        ),
        "gpr_set_prior_mean_potential": (
            "core_fn",
            "_core",
            "set_prior_mean_potential",
            ("spec",),
            "None",
            ("InternalError",),
        ),
        "gpr_training_product_configured": (
            "core_fn",
            "_core",
            "training_product_configured",
            (),
            "bool",
            (),
        ),
        "gpr_check_model_package": (
            "core_fn",
            "_core",
            "check_model_package",
            ("path",),
            "None",
            (),
        ),
        "gpr_train_phase_reset": (
            "core_fn",
            "_core",
            "train_phase_reset",
            (),
            "None",
            (),
        ),
        "gpr_train_phase_read": (
            "core_fn",
            "_core",
            "train_phase_read",
            (),
            "dict[str, float]",
            (),
        ),
        "gpr_train_phase_read_leaves": (
            "core_fn",
            "_core",
            "train_phase_read_leaves",
            (),
            "dict[str, float]",
            (),
        ),
        "gpr_atoms_config_defaults": (
            "core_cls",
            "_core",
            "AtomsConfiguration.__init__",
            (),
            "None",
            (),
        ),
        "gpr_atoms_simple": (
            "core_cls",
            "_core",
            "AtomsConfiguration.__init__",
            (),
            "None",
            (),
        ),
        "gpr_atoms_create": (
            "core_fn",
            "_core",
            "initialize_atoms_config",
            ("atoms_config", "atom_types", "R_init", "actdist_fro", "n_atom_types"),
            "None",
            ("InvalidArgumentError",),
        ),
        "gpr_atoms_create_simple": (
            "core_cls",
            "_core",
            "AtomsConfiguration.__init__",
            (),
            "None",
            (),
        ),
        "gpr_atoms_destroy": (
            "core_cls",
            "_core",
            "AtomsConfiguration.clear",
            (),
            "None",
            (),
        ),
        "gpr_atoms_n_moving": (
            "core_cls",
            "_core",
            "AtomsConfiguration.count_moving_atoms",
            (),
            "int",
            (),
        ),
        "gpr_atoms_n_pairtypes": (
            "core_cls",
            "_core",
            "AtomsConfiguration.n_pairtypes",
            (),
            "int",
            (),
        ),
        "gpr_model_config_defaults": (
            "pkg_fn",
            "_api",
            "default_gpr_parameters",
            (),
            "",
            (),
        ),
        "gpr_model_create": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.__init__",
            (),
            "None",
            (),
        ),
        "gpr_model_destroy": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.__init__",
            (),
            "None",
            (),
        ),
        "gpr_model_type": (
            "core_cls",
            "_core",
            "StudentTProcessRegression.get_tp_prefactor",
            (),
            "float",
            (),
        ),
        "gpr_model_init": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.initialize",
            ("parameters", "atoms_config"),
            "None",
            (),
        ),
        "gpr_model_train": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.optimize",
            ("observations",),
            "None",
            (),
        ),
        "gpr_model_train_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.optimize",
            ("observations",),
            "None",
            (),
        ),
        "gpr_model_train_marginal_likelihood_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.train_marginal_likelihood",
            ("observations",),
            "dict[",
            ("InvalidArgumentError",),
        ),
        "gpr_model_update": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.update",
            ("observations", "new_observations"),
            "Observation",
            ("NotTrainedError", "InvalidArgumentError"),
        ),
        "gpr_model_update_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.update",
            ("observations", "new_observations"),
            "Observation",
            ("NotTrainedError", "InvalidArgumentError"),
        ),
        "gpr_model_append_fixed_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.append_fixed",
            ("observations", "new_observations"),
            "Observation",
            ("NotTrainedError", "InvalidArgumentError", "UnsupportedError"),
        ),
        "gpr_model_calibrate_forces_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.calibrate_forces",
            ("held_out", "nominal_probability"),
            "dict[",
            ("NotTrainedError", "InvalidArgumentError"),
        ),
        "gpr_model_calibrate_loo_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.calibrate_loo",
            ("nominal_probability",),
            "dict[",
            ("NotTrainedError",),
        ),
        "gpr_model_predict": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.predict",
            ("positions",),
            "tuple[",
            ("NotTrainedError", "InvalidArgumentError"),
        ),
        "gpr_model_predict_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.predict",
            ("positions",),
            "tuple[",
            ("NotTrainedError", "InvalidArgumentError"),
        ),
        "gpr_model_predict_variance": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.predict_variance",
            ("positions",),
            "tuple[",
            ("NotTrainedError", "InvalidArgumentError"),
        ),
        "gpr_model_predict_variance_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.predict_variance",
            ("positions",),
            "tuple[",
            ("NotTrainedError", "InvalidArgumentError"),
        ),
        "gpr_model_predict_full": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.predict_full",
            ("positions",),
            "tuple[",
            ("NotTrainedError", "InvalidArgumentError"),
        ),
        "gpr_model_predict_full_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.predict_full",
            ("positions",),
            "tuple[",
            ("NotTrainedError", "InvalidArgumentError"),
        ),
        "gpr_model_predict_batch": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.predict_batch",
            ("positions", "with_variance"),
            "tuple[",
            ("NotTrainedError", "InvalidArgumentError"),
        ),
        "gpr_model_predict_batch_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.predict_batch",
            ("positions", "with_variance"),
            "tuple[",
            ("NotTrainedError", "InvalidArgumentError"),
        ),
        "gpr_model_predict_hessian": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.predict_hessian",
            ("positions",),
            "NDArray[np.float64]",
            ("NotTrainedError", "InvalidArgumentError", "UnsupportedError"),
        ),
        "gpr_model_predict_hessian_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.predict_hessian",
            ("positions",),
            "NDArray[np.float64]",
            ("NotTrainedError", "InvalidArgumentError", "UnsupportedError"),
        ),
        "gpr_model_predict_hessian_action": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.predict_hessian_action",
            ("positions", "direction"),
            "NDArray[np.float64]",
            ("NotTrainedError", "InvalidArgumentError", "UnsupportedError"),
        ),
        "gpr_model_predict_hessian_action_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.predict_hessian_action",
            ("positions", "direction"),
            "NDArray[np.float64]",
            ("NotTrainedError", "InvalidArgumentError", "UnsupportedError"),
        ),
        "gpr_model_prediction_supported": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.prediction_supported",
            ("positions", "atoms_config", "observations"),
            "bool",
            ("InvalidArgumentError",),
        ),
        "gpr_model_prediction_supported_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.prediction_supported",
            ("positions", "atoms_config", "observations"),
            "bool",
            ("InvalidArgumentError",),
        ),
        "gpr_model_prediction_factors": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.prediction_factors",
            ("positions",),
            "tuple[",
            ("NotTrainedError", "InvalidArgumentError"),
        ),
        "gpr_model_fit_iterations": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.fit_iterations",
            (),
            "int",
            (),
        ),
        "gpr_model_fit_restarts": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.fit_restarts",
            (),
            "int",
            (),
        ),
        "gpr_model_fit_stop_reason": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.fit_stop_reason",
            (),
            "str",
            (),
        ),
        "gpr_model_fit_kept": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.fit_kept",
            (),
            "tuple[",
            (),
        ),
        "gpr_model_n_lengthscales": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.n_lengthscales",
            (),
            "int",
            (),
        ),
        "gpr_model_get_lengthscales": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.get_length_scales",
            (),
            "list[float]",
            (),
        ),
        "gpr_model_set_lengthscales": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.set_length_scales",
            ("length_scales",),
            "None",
            (),
        ),
        "gpr_model_get_magn_sigma2": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.get_magn_sigma2",
            (),
            "float",
            (),
        ),
        "gpr_model_set_magn_sigma2": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.set_magn_sigma2",
            ("magn_sigma2",),
            "None",
            (),
        ),
        "gpr_model_get_sigma2": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.get_sigma2",
            (),
            "float",
            (),
        ),
        "gpr_model_set_sigma2": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.set_sigma2",
            ("sigma2", "observations"),
            "None",
            ("InvalidArgumentError",),
        ),
        "gpr_model_set_rff_features": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.set_rff_features_requested",
            ("n_features",),
            "None",
            (),
        ),
        "gpr_model_set_rigid_null_deflation": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.set_rigid_null_deflation",
            ("enabled",),
            "None",
            ("InvalidArgumentError",),
        ),
        "gpr_model_get_rigid_null_deflation": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.rigid_null_deflation_enabled",
            (),
            "bool",
            (),
        ),
        "gpr_model_set_fit_rows": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.set_fit_rows",
            ("rows",),
            "None",
            ("InvalidArgumentError",),
        ),
        "gpr_model_set_prior_mean_potential": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.set_prior_mean_potential",
            ("spec",),
            "None",
            ("InvalidArgumentError",),
        ),
        "gpr_model_get_fit_rows": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.get_fit_rows",
            (),
            "int",
            (),
        ),
        "gpr_model_predict_energy_variance_interval": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.predict_energy_variance_interval",
            ("positions",),
            "tuple[",
            (
                "NotTrainedError",
                "InvalidArgumentError",
                "UnsupportedError",
                "CholeskyError",
            ),
        ),
        "gpr_model_predict_energy_variance_interval_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.predict_energy_variance_interval",
            ("positions",),
            "tuple[",
            (
                "NotTrainedError",
                "InvalidArgumentError",
                "UnsupportedError",
                "CholeskyError",
            ),
        ),
        "gpr_model_get_noise_floor_report": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.noise_floor_report",
            (),
            "NoiseFloorReport",
            ("NotTrainedError", "UnsupportedError", "CholeskyError"),
        ),
        "gpr_model_get_rff_selection": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.rff_feature_selection",
            (),
            "RFFFeatureSelection",
            (),
        ),
        "gpr_model_get_jitter": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.get_jitter",
            (),
            "float",
            (),
        ),
        "gpr_model_set_hssvd_backend": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.set_hssvd_backend",
            ("enabled",),
            "None",
            (),
        ),
        "gpr_model_get_hssvd_backend": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.get_hssvd_backend",
            (),
            "bool",
            (),
        ),
        "gpr_model_n_observations": (
            "pkg_cls",
            "gp",
            "GaussianProcess.n_observations",
            (),
            "int",
            (),
        ),
        "gpr_model_get_alpha": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.get_alpha",
            (),
            "NDArray[np.float64]",
            ("NotTrainedError",),
        ),
        "gpr_model_tp_prefactor": (
            "core_cls",
            "_core",
            "StudentTProcessRegression.get_tp_prefactor",
            (),
            "float",
            (),
        ),
        "gpr_potential_from_force": (
            "core_cls",
            "_core",
            "PotentialWrapper.__init__",
            ("fn",),
            "None",
            (),
        ),
        "gpr_potential_from_force_with_uncertainty": (
            "core_cls",
            "_core",
            "PotentialWrapper.from_rgpot",
            ("pot",),
            "PotentialWrapper",
            ("NullHandleError",),
        ),
        "gpr_potential_destroy": (
            "core_cls",
            "_core",
            "PotentialWrapper.__init__",
            ("fn",),
            "None",
            (),
        ),
        "gpr_potential_force": (
            "core_cls",
            "_core",
            "PotentialWrapper.force",
            ("positions", "atomic_numbers", "box"),
            "tuple[float, NDArray[np.float64]]",
            (),
        ),
        "gpr_potential_force_with_uncertainty": (
            "core_cls",
            "_core",
            "PotentialWrapper.force_with_uncertainty",
            ("positions", "atomic_numbers", "box"),
            "tuple[float, NDArray[np.float64], float, float]",
            (),
        ),
        "gpr_dimer_config_defaults": (
            "core_fn",
            "_core",
            "canonical_dimer_parameters",
            ("report_level",),
            "dict[str, Any]",
            (),
        ),
        "gpr_dimer_search": (
            "core_cls",
            "_core",
            "AtomicDimer.execute",
            ("potential",),
            "None",
            ("InvalidArgumentError",),
        ),
        "gpr_dimer_search_potential": (
            "core_cls",
            "_core",
            "AtomicDimer.execute",
            ("potential",),
            "None",
            ("InvalidArgumentError",),
        ),
        "gpr_dimer_search_report": (
            "core_cls",
            "_core",
            "AtomicDimer.get_termination_reason",
            (),
            "str",
            (),
        ),
        "gpr_dimer_search_training": (
            "core_cls",
            "_core",
            "AtomicDimer.set_max_observations",
            ("max_observations",),
            "None",
            (),
        ),
        "gpr_training_config_defaults": (
            "core_cls",
            "_core",
            "AtomicDimer.max_observations",
            (),
            "int",
            (),
        ),
        "gpr_neb_config_defaults": (
            "core_cls",
            "_core",
            "GPNEBConfig.__init__",
            (),
            "None",
            (),
        ),
        "gpr_local_band_config_defaults": (
            "core_cls",
            "_core",
            "LocalBandConfig.__init__",
            (),
            "None",
            (),
        ),
        "gpr_periodic_band_config_defaults": (
            "core_cls",
            "_core",
            "PeriodicBandConfig.__init__",
            (),
            "None",
            (),
        ),
        "gpr_neb_request_index_certificate": (
            "core_fn",
            "_core",
            "neb_request_index_certificate",
            ("enable", "step"),
            "None",
            ("InvalidArgumentError",),
        ),
        "gpr_neb_request_sidpp": (
            "core_fn",
            "_core",
            "neb_request_sidpp",
            ("enable",),
            "None",
            (),
        ),
        "gpr_neb_request_vibrational_stencil": (
            "core_fn",
            "_core",
            "neb_request_vibrational_stencil",
            ("mode",),
            "None",
            (),
        ),
        "gpr_neb_request_rgmin_method": (
            "core_fn",
            "_core",
            "neb_request_rgmin_method",
            ("name",),
            "None",
            (),
        ),
        "gpr_neb_request_restart": (
            "core_fn",
            "_core",
            "neb_request_restart",
            ("path",),
            "None",
            (),
        ),
        "gpr_set_tile_threads": (
            "core_fn",
            "_core",
            "set_tile_threads",
            ("threads",),
            "None",
            (),
        ),
        "gpr_tile_threads": (
            "core_fn",
            "_core",
            "tile_threads",
            (),
            "int",
            (),
        ),
        "gpr_build_report": (
            "core_fn",
            "_core",
            "build_report",
            (),
            "str",
            (),
        ),
        "gpr_potential_from_name": (
            "core_fn",
            "_core",
            "potential_from_name",
            ("name", "parameters"),
            "NamedPotential",
            (),
        ),
        "gpr_minimize_potential": (
            "core_fn",
            "_core",
            "minimize_potential",
            ("pot", "atomic_nrs", "box", "x_init", "atoms", "max_iter"),
            "tuple[",
            (),
        ),
        "gpr_neb_search": (
            "core_fn",
            "_core",
            "gp_neb",
            ("oracle", "initial", "final_state", "n_images", "config"),
            "GPNEBResult",
            (),
        ),
        "gpr_neb_search_potential": (
            "core_fn",
            "_core",
            "neb_search_potential",
            (
                "potential",
                "atomic_numbers",
                "box",
                "initial",
                "final_state",
                "n_images",
                "config",
            ),
            "GPNEBResult",
            (),
        ),
        "gpr_neb_search_gp": (
            "core_fn",
            "_core",
            "gp_neb",
            (
                "oracle",
                "initial",
                "final_state",
                "n_images",
                "config",
                "gp_params",
                "atoms_config",
            ),
            "GPNEBResult",
            (),
        ),
        "gpr_neb_search_gp_potential": (
            "core_fn",
            "_core",
            "neb_search_gp_potential",
            (
                "potential",
                "atoms_config",
                "initial",
                "final_state",
                "n_images",
                "config",
                "box",
                "gp_params",
            ),
            "GPNEBResult",
            (),
        ),
        "gpr_neb_search_local": (
            "core_fn",
            "_core",
            "neb_search_local",
            (
                "oracle",
                "initial",
                "final_state",
                "n_images",
                "atoms_config",
                "box",
                "config",
                "local_config",
            ),
            "GPNEBResult",
            (),
        ),
        "gpr_neb_search_local_potential": (
            "core_fn",
            "_core",
            "neb_search_local_potential",
            (
                "potential",
                "initial",
                "final_state",
                "n_images",
                "atomic_numbers",
                "box",
                "atoms_config",
                "config",
                "local_config",
            ),
            "GPNEBResult",
            (),
        ),
        "gpr_neb_search_periodic": (
            "core_fn",
            "_core",
            "neb_search_periodic",
            (
                "oracle",
                "initial",
                "final_state",
                "n_images",
                "atoms_config",
                "box",
                "periodic_config",
                "local_config",
            ),
            "GPNEBResult",
            (),
        ),
        "gpr_neb_search_periodic_potential": (
            "core_fn",
            "_core",
            "neb_search_periodic_potential",
            (
                "potential",
                "initial",
                "final_state",
                "n_images",
                "atomic_numbers",
                "box",
                "atoms_config",
                "periodic_config",
                "local_config",
            ),
            "GPNEBResult",
            (),
        ),
        "gpr_ocineb_config_defaults": (
            "core_cls",
            "_core",
            "OCINEBConfig.__init__",
            (),
            "None",
            (),
        ),
        "gpr_ocineb_search": (
            "core_fn",
            "_core",
            "run_ocineb",
            (
                "oracle",
                "initial",
                "final_state",
                "n_images",
                "config",
                "oci_config",
                "gp_params",
                "atoms_config",
            ),
            "OCINEBResult",
            (),
        ),
        "gpr_neb_result_converged": (
            "core_cls",
            "_core",
            "GPNEBResult.converged",
            (),
            "bool",
            (),
        ),
        "gpr_neb_result_convergence_status": (
            "core_cls",
            "_core",
            "GPNEBResult.convergence_status",
            (),
            "str",
            (),
        ),
        "gpr_neb_result_oracle_calls": (
            "core_cls",
            "_core",
            "GPNEBResult.oracle_calls",
            (),
            "int",
            (),
        ),
        "gpr_neb_result_outer_iterations": (
            "core_cls",
            "_core",
            "GPNEBResult.outer_iterations",
            (),
            "int",
            (),
        ),
        "gpr_neb_result_barrier": (
            "core_cls",
            "_core",
            "GPNEBResult.barrier_energy",
            (),
            "float",
            (),
        ),
        "gpr_neb_result_max_energy_image": (
            "core_cls",
            "_core",
            "GPNEBResult.max_energy_image",
            (),
            "int",
            (),
        ),
        "gpr_neb_result_n_images": (
            "core_cls",
            "_core",
            "GPNEBResult.path",
            (),
            "NEBPath | None",
            (),
        ),
        "gpr_neb_result_image_positions": (
            "core_cls",
            "_core",
            "GPNEBResult.image_positions",
            ("i",),
            "NDArray[np.float64]",
            (),
        ),
        "gpr_neb_result_image_energy": (
            "core_cls",
            "_core",
            "GPNEBResult.image_energies",
            (),
            "NDArray[np.float64]",
            (),
        ),
        "gpr_neb_result_all_energies": (
            "core_cls",
            "_core",
            "GPNEBResult.image_energies",
            (),
            "NDArray[np.float64]",
            (),
        ),
        "gpr_neb_result_destroy": ("core_cls", "_core", "GPNEBResult.path", (), "", ()),
        "gpr_neb_result_report": (
            "core_cls",
            "_core",
            "GPNEBResult.reverse_barrier_energy",
            (),
            "float",
            (),
        ),
        "gpr_minimize_config_defaults": (
            "core_cls",
            "_core",
            "MinimizationConfig.__init__",
            (),
            "None",
            (),
        ),
        "gpr_minimize_request_max_inner_steps": (
            "core_fn",
            "_core",
            "minimize_request_max_inner_steps",
            ("max_inner_steps",),
            "None",
            (),
        ),
        "gpr_minimize": (
            "core_fn",
            "_core",
            "gp_minimize",
            ("oracle", "x_init", "atoms_config", "config"),
            "MinimizationResult",
            (),
        ),
        "gpr_potential_lj": (
            "core_fn",
            "_core",
            "potential_lj",
            ("positions", "n_atoms", "epsilon", "sigma"),
            "tuple[float, NDArray[np.float64]]",
            ("InvalidArgumentError",),
        ),
        "gpr_potential_muller_brown": (
            "core_fn",
            "_core",
            "potential_muller_brown",
            ("xy",),
            "tuple[float, NDArray[np.float64]]",
            ("InvalidArgumentError",),
        ),
        "gpr_potential_leps": (
            "core_fn",
            "_core",
            "potential_leps",
            ("r",),
            "tuple[float, NDArray[np.float64]]",
            ("InvalidArgumentError",),
        ),
        "gpr_oracle_lj": (
            "core_fn",
            "_core",
            "potential_lj",
            ("positions", "n_atoms", "epsilon", "sigma"),
            "tuple[float, NDArray[np.float64]]",
            (),
        ),
        "gpr_oracle_muller_brown": (
            "core_fn",
            "_core",
            "potential_muller_brown",
            ("xy",),
            "tuple[float, NDArray[np.float64]]",
            (),
        ),
        "gpr_oracle_leps": (
            "core_fn",
            "_core",
            "potential_leps",
            ("r",),
            "tuple[float, NDArray[np.float64]]",
            (),
        ),
        "gpr_derivative_options_defaults": (
            "core_cls",
            "_core",
            "DerivativeOptions.__init__",
            (),
            "None",
            (),
        ),
        "gpr_model_mean_hessian_batch": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.mean_hessian_batch",
            ("points", "options", "residuals"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_mean_hessian_batch_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.mean_hessian_batch",
            ("points", "options", "residuals"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_mean_hessian_action_batch": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.mean_hessian_action_batch",
            ("points", "vectors", "options"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_mean_hessian_action_batch_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.mean_hessian_action_batch",
            ("points", "vectors", "options"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_hessian_bilinear_covariance": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.hessian_bilinear_covariance",
            ("points", "left", "right", "options"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_hessian_bilinear_covariance_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.hessian_bilinear_covariance",
            ("points", "left", "right", "options"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_hessian_trace_variance": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.hessian_trace_variance",
            ("points", "weights", "options"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_hessian_trace_variance_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.hessian_trace_variance",
            ("points", "weights", "options"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_posterior_variance_batch": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.posterior_variance_batch",
            ("points", "options"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_posterior_variance_batch_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.posterior_variance_batch",
            ("points", "options"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_posterior_covariance_batch": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.posterior_covariance_batch",
            ("points", "options"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_posterior_covariance_batch_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.posterior_covariance_batch",
            ("points", "options"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_condition_fixed": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.condition_fixed",
            ("training", "added", "queries", "options", "hessian", "hvp"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_condition_fixed_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.condition_fixed",
            ("training", "added", "queries", "options", "hessian", "hvp"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_condition_fixed_hessian": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.condition_fixed",
            ("training", "added", "queries", "options", "hessian", "hvp"),
            "DerivativeReport",
            (),
        ),
        "gpr_model_condition_fixed_hessian_checked": (
            "core_cls",
            "_core",
            "GaussianProcessRegression.condition_fixed",
            ("training", "added", "queries", "options", "hessian", "hvp"),
            "DerivativeReport",
            (),
        ),
        "gpr_htst_options_defaults": (
            "core_cls",
            "_core",
            "HtstOptions.__init__",
            (),
            "None",
            (),
        ),
        "gpr_htst_half_from_hessian": (
            "core_fn",
            "_core",
            "htst_half_from_hessian",
            ("hessian", "x", "kind", "options", "masses"),
            "HtstHalf",
            ("InvalidArgumentError",),
        ),
        "gpr_htst_half_from_hessian_checked": (
            "core_fn",
            "_core",
            "htst_half_from_hessian",
            ("hessian", "x", "kind", "options", "masses"),
            "HtstHalf",
            ("InvalidArgumentError",),
        ),
        "gpr_htst_half": (
            "core_fn",
            "_core",
            "htst_half",
            ("x", "kind", "model", "oracle", "options", "masses"),
            "HtstHalf",
            ("InvalidArgumentError", "NotTrainedError"),
        ),
        "gpr_htst_half_checked": (
            "core_fn",
            "_core",
            "htst_half",
            ("x", "kind", "model", "oracle", "options", "masses"),
            "HtstHalf",
            ("InvalidArgumentError", "NotTrainedError"),
        ),
        "gpr_htst_ln_prefactor": (
            "core_fn",
            "_core",
            "htst_ln_prefactor",
            ("minimum", "saddle"),
            "tuple[float, float]",
            (),
        ),
        "gpr_request_prefactor": (
            "core_fn",
            "_core",
            "request_prefactor",
            ("options", "masses"),
            "None",
            (),
        ),
        "gpr_search_prefactor": (
            "core_fn",
            "_core",
            "search_prefactor",
            ("point",),
            "HtstHalf",
            ("UnsupportedError",),
        ),
        "gpr_search_prefactor_checked": (
            "core_fn",
            "_core",
            "search_prefactor",
            ("point",),
            "HtstHalf",
            ("UnsupportedError",),
        ),
        "gpr_neb_result_prefactor": (
            "core_cls",
            "_core",
            "GPNEBResult.prefactor",
            ("point",),
            "HtstHalf",
            ("UnsupportedError",),
        ),
        "gpr_neb_result_prefactor_checked": (
            "core_cls",
            "_core",
            "GPNEBResult.prefactor",
            ("point",),
            "HtstHalf",
            ("UnsupportedError",),
        ),
    }
    contracts.update(
        {
            "gpr_bq_config_defaults": (
                "core_cls",
                "_core",
                "BQConfig.__init__",
                (),
                "None",
                (),
            ),
            "gpr_bq_create": (
                "core_cls",
                "_core",
                "BayesianQuadrature.__init__",
                ("config",),
                "None",
                (),
            ),
            "gpr_bq_destroy": (
                "core_cls",
                "_core",
                "BayesianQuadrature.__init__",
                (),
                "None",
                (),
            ),
            "gpr_bq_reset": (
                "core_cls",
                "_core",
                "BayesianQuadrature.reset",
                ("config",),
                "None",
                (),
            ),
            "gpr_bq_dimension": (
                "core_cls",
                "_core",
                "BayesianQuadrature.dimension",
                (),
                "int",
                (),
            ),
            "gpr_bq_n_observations": (
                "core_cls",
                "_core",
                "BayesianQuadrature.n_observations",
                (),
                "int",
                (),
            ),
            "gpr_bq_n_lengthscales": (
                "core_cls",
                "_core",
                "BayesianQuadrature.n_lengthscales",
                (),
                "int",
                (),
            ),
            "gpr_bq_train_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.train",
                ("x", "y", "noise_var"),
                "None",
                (),
            ),
            "gpr_bq_train_bounded_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.train_bounded",
                ("x", "y", "noise_var", "lower", "upper"),
                "None",
                (),
            ),
            "gpr_bq_append_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.append",
                ("x", "y", "noise_var", "refit"),
                "None",
                (),
            ),
            "gpr_bq_fit_hyperparameters_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.fit_hyperparameters",
                ("mode",),
                "dict[",
                (),
            ),
            "gpr_bq_get_lengthscales_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.lengthscales",
                (),
                "list[float]",
                (),
            ),
            "gpr_bq_set_lengthscales_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.lengthscales",
                (),
                "list[float]",
                (),
            ),
            "gpr_bq_get_magn_sigma2": (
                "core_cls",
                "_core",
                "BayesianQuadrature.magn_sigma2",
                (),
                "float",
                (),
            ),
            "gpr_bq_set_magn_sigma2": (
                "core_cls",
                "_core",
                "BayesianQuadrature.magn_sigma2",
                (),
                "float",
                (),
            ),
            "gpr_bq_get_extra_sigma2": (
                "core_cls",
                "_core",
                "BayesianQuadrature.extra_sigma2",
                (),
                "float",
                (),
            ),
            "gpr_bq_set_extra_sigma2": (
                "core_cls",
                "_core",
                "BayesianQuadrature.extra_sigma2",
                (),
                "float",
                (),
            ),
            "gpr_bq_predict_batch_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.predict",
                ("x",),
                "tuple[",
                (),
            ),
            "gpr_bq_kernel_mean_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.kernel_mean",
                ("lower", "upper", "x"),
                "NDArray",
                (),
            ),
            "gpr_bq_kernel_double_integral_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.kernel_double_integral",
                ("lower", "upper"),
                "float",
                (),
            ),
            "gpr_bq_integrate_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.integrate",
                ("lower", "upper"),
                "tuple[",
                (),
            ),
            "gpr_bq_integrate_measure_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.integrate_measure",
                ("kind", "lower", "upper", "mean", "covariance"),
                "tuple[",
                (),
            ),
            "gpr_bq_integrate_uncertainty_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.integrate_uncertainty",
                ("kind", "lower", "upper", "mean", "covariance"),
                "BQUncertainty",
                (),
            ),
            "gpr_bq_set_basis": (
                "core_cls",
                "_core",
                "BayesianQuadrature.set_basis",
                ("basis",),
                "None",
                (),
            ),
            "gpr_bq_get_basis": (
                "core_cls",
                "_core",
                "BayesianQuadrature.basis",
                (),
                "BQBasis",
                (),
            ),
            "gpr_bq_integrate_report_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.integrate_report",
                ("lower", "upper"),
                "BQIntegralReport",
                (),
            ),
            "gpr_bq_integrate_cumulative_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.integrate_cumulative",
                ("lower", "upper_limits"),
                "tuple[",
                (),
            ),
            "gpr_bq_sample_cumulative_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.sample_cumulative",
                ("lower", "upper_limits", "n_draws", "seed"),
                "NDArray",
                (),
            ),
            "gpr_bq_candidate_variance_reduction_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.candidate_variance_reduction",
                ("lower", "upper", "candidates", "noise_var"),
                "NDArray",
                (),
            ),
            "gpr_bq_select_batch_candidates_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.select_batch_candidates",
                ("lower", "upper", "candidates", "noise_var", "batch_size"),
                "tuple[",
                (),
            ),
            "gpr_bq_calibrate_loo_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.calibrate_loo",
                ("nominal_probability",),
                "dict[",
                (),
            ),
            "gpr_bq_calibrate_loo_scores_checked": (
                "core_cls",
                "_core",
                "BayesianQuadrature.calibrate_loo_scores",
                ("nominal_probability",),
                "tuple[",
                (),
            ),
        }
    )
    contracts.update(
        {
            "gpr_fes_config_init": (
                "core_cls",
                "_core",
                "FESConfig.__init__",
                (),
                "None",
                (),
            ),
            "gpr_fes_create": (
                "core_cls",
                "_core",
                "FreeEnergySurrogate.__init__",
                ("dimension", "config", "grad_noise_var"),
                "None",
                (),
            ),
            "gpr_fes_destroy": (
                "core_cls",
                "_core",
                "FreeEnergySurrogate.__init__",
                (),
                "None",
                (),
            ),
            "gpr_fes_dimension": (
                "core_cls",
                "_core",
                "FreeEnergySurrogate.dimension",
                (),
                "int",
                (),
            ),
            "gpr_fes_n_observations": (
                "core_cls",
                "_core",
                "FreeEnergySurrogate.n_observations",
                (),
                "int",
                (),
            ),
            "gpr_fes_noise_from_weights_checked": (
                "core_fn",
                "_core",
                "fes_noise_from_weights",
                ("weights", "reference_variance", "min_relative_weight"),
                "NDArray",
                (),
            ),
            "gpr_fes_train_checked": (
                "core_cls",
                "_core",
                "FreeEnergySurrogate.train",
                ("s", "F", "F_noise_var", "grad_F", "grad_noise_var", "grad_present"),
                "None",
                (),
            ),
            "gpr_fes_predict_batch_checked": (
                "core_cls",
                "_core",
                "FreeEnergySurrogate.predict",
                ("s", "with_gradient", "with_variance"),
                "tuple[",
                (),
            ),
            "gpr_fes_rate_config_init": (
                "core_cls",
                "_core",
                "FESRateConfig.__init__",
                (),
                "None",
                (),
            ),
            "gpr_fes_rate_path_checked": (
                "core_cls",
                "_core",
                "FreeEnergySurrogate.rate_path",
                ("path", "reactant_index", "product_index", "diffusion", "config"),
                "FESRateReport",
                (),
            ),
            "gpr_sgp_create": (
                "core_cls",
                "_core",
                "ScalarSurrogate.__init__",
                ("dimension", "kernel"),
                "None",
                (),
            ),
            "gpr_sgp_destroy": (
                "core_cls",
                "_core",
                "ScalarSurrogate.__init__",
                (),
                "None",
                (),
            ),
            "gpr_sgp_n_observations": (
                "core_cls",
                "_core",
                "ScalarSurrogate.n_observations",
                (),
                "int",
                (),
            ),
            "gpr_sgp_set_kernel": (
                "core_cls",
                "_core",
                "ScalarSurrogate.set_kernel",
                ("kernel",),
                "None",
                (),
            ),
            "gpr_sgp_set_mean_basis": (
                "core_cls",
                "_core",
                "ScalarSurrogate.set_mean_basis",
                ("basis",),
                "None",
                (),
            ),
            "gpr_sgp_set_hyperparameters_checked": (
                "core_cls",
                "_core",
                "ScalarSurrogate.set_hyperparameters",
                ("length_scales", "signal_variance", "noise_variance"),
                "None",
                (),
            ),
            "gpr_sgp_get_hyperparameters_checked": (
                "core_cls",
                "_core",
                "ScalarSurrogate.hyperparameters",
                (),
                "tuple[",
                (),
            ),
            "gpr_sgp_observe_checked": (
                "core_cls",
                "_core",
                "ScalarSurrogate.observe",
                ("x", "y", "noise_var"),
                "None",
                (),
            ),
            "gpr_sgp_fit_checked": (
                "core_cls",
                "_core",
                "ScalarSurrogate.fit",
                ("optimize", "n_starts"),
                "float",
                (),
            ),
            "gpr_sgp_predict_checked": (
                "core_cls",
                "_core",
                "ScalarSurrogate.predict",
                ("x", "query_noise_var"),
                "tuple[",
                (),
            ),
            "gpr_sgp_noise_reduction_checked": (
                "core_cls",
                "_core",
                "ScalarSurrogate.noise_reduction",
                ("query", "reductions"),
                "NDArray",
                (),
            ),
            "gpr_hgp_create": (
                "core_cls",
                "_core",
                "HessianSurrogate.__init__",
                ("atom_types",),
                "None",
                (),
            ),
            "gpr_hgp_destroy": (
                "core_cls",
                "_core",
                "HessianSurrogate.__init__",
                (),
                "None",
                (),
            ),
            "gpr_hgp_n_observations": (
                "core_cls",
                "_core",
                "HessianSurrogate.n_observations",
                (),
                "int",
                (),
            ),
            "gpr_hgp_get_hyperparameters_checked": (
                "core_cls",
                "_core",
                "HessianSurrogate.hyperparameters",
                (),
                "tuple[",
                (),
            ),
            "gpr_hgp_observe_checked": (
                "core_cls",
                "_core",
                "HessianSurrogate.observe",
                (
                    "positions",
                    "energies",
                    "gradients",
                    "hessians",
                    "noise_energy",
                    "noise_gradient",
                    "noise_hessian",
                ),
                "None",
                (),
            ),
            "gpr_hgp_fit_checked": (
                "core_cls",
                "_core",
                "HessianSurrogate.fit",
                ("optimize",),
                "float",
                (),
            ),
            "gpr_hgp_predict_checked": (
                "core_cls",
                "_core",
                "HessianSurrogate.predict",
                ("positions", "hessian"),
                "tuple[",
                (),
            ),
            "gpr_psearch_create": (
                "core_cls",
                "_core",
                "ParameterSearch.__init__",
                ("lower", "upper", "axis_kind", "kernel", "noisy"),
                "None",
                (),
            ),
            "gpr_psearch_destroy": (
                "core_cls",
                "_core",
                "ParameterSearch.__init__",
                (),
                "None",
                (),
            ),
            "gpr_psearch_set_allowed_values_checked": (
                "core_cls",
                "_core",
                "ParameterSearch.set_allowed_values",
                ("axis", "values", "categorical"),
                "None",
                (),
            ),
            "gpr_psearch_observe_checked": (
                "core_cls",
                "_core",
                "ParameterSearch.observe",
                ("x", "y", "noise_var", "constraint"),
                "None",
                (),
            ),
            "gpr_psearch_propose_checked": (
                "core_cls",
                "_core",
                "ParameterSearch.propose",
                ("q",),
                "NDArray",
                (),
            ),
            "gpr_psearch_best_checked": (
                "core_cls",
                "_core",
                "ParameterSearch.best",
                (),
                "tuple[",
                (),
            ),
        }
    )

    missing_funcs: list[str] = []
    for fn in spec["functions"]:
        spec_entry = contracts.get(fn)
        if spec_entry is None:
            missing_funcs.append(fn)
            errors.append(f"python: unmapped C function {fn}")
            continue
        kind, owner, sym, req_params, ret_sub, req_statuses = spec_entry
        if kind == "core_attr":
            if sym not in pyi_ast["attrs"] or sym not in core_cpp:
                missing_funcs.append(fn)
                errors.append(f"python: missing _core attribute {sym} for {fn}")
            continue
        if kind == "core_fn":
            sig = pyi_ast["funcs"].get(sym)
            cpp_body = cpp_bindings["mod_funcs"].get(sym)
            if sig is None or cpp_body is None:
                missing_funcs.append(fn)
                errors.append(
                    f"python: missing _core function {sym} for {fn} (pyi={sig is not None}, cpp={cpp_body is not None})"
                )
                continue
            for p in req_params:
                if p not in sig["all_params"]:
                    errors.append(
                        f"python: _core.{sym} signature missing parameter {p!r} for {fn}"
                    )
                if f'"{p}"_a' not in cpp_body:
                    errors.append(
                        f"python: _core.cpp binding for {sym} missing argument literal {p!r} for {fn}"
                    )
            if ret_sub and ret_sub not in sig["returns"]:
                errors.append(
                    f"python: _core.{sym} return annotation {sig['returns']!r} lacks {ret_sub!r} for {fn}"
                )
            for st in req_statuses:
                if f'"{st}"' not in cpp_body:
                    errors.append(
                        f"python: _core.cpp {sym} does not raise {st} for {fn}"
                    )
        elif kind == "core_cls":
            cls_name, mem_name = sym.split(".", 1)
            pyi_cls = pyi_ast["classes"].get(cls_name)
            cpp_cls = cpp_bindings["classes"].get(cls_name)
            if pyi_cls is None or cpp_cls is None:
                missing_funcs.append(fn)
                errors.append(f"python: missing _core class {cls_name} for {fn}")
                continue
            sig = pyi_cls["methods"].get(mem_name)
            is_attr = mem_name in pyi_cls["attrs"]
            cpp_body = (
                _cpp_class_member_body(cpp_cls, mem_name)
                if mem_name != "__init__"
                else cpp_cls
            )
            if (sig is None and not is_attr) or cpp_body is None:
                missing_funcs.append(fn)
                errors.append(
                    f"python: missing _core.{cls_name}.{mem_name} for {fn} (pyi={sig is not None or is_attr}, cpp={cpp_body is not None})"
                )
                continue
            if sig is not None:
                for p in req_params:
                    if p not in sig["all_params"]:
                        errors.append(
                            f"python: _core.{cls_name}.{mem_name} signature missing parameter {p!r} for {fn}"
                        )
                    if f'"{p}"_a' not in cpp_body:
                        errors.append(
                            f"python: _core.cpp {cls_name}.{mem_name} missing argument literal {p!r} for {fn}"
                        )
                if ret_sub and ret_sub not in sig["returns"]:
                    errors.append(
                        f"python: _core.{cls_name}.{mem_name} return annotation {sig['returns']!r} lacks {ret_sub!r} for {fn}"
                    )
            for st in req_statuses:
                if f'"{st}"' not in cpp_body:
                    errors.append(
                        f"python: _core.cpp {cls_name}.{mem_name} does not raise {st} for {fn}"
                    )
        elif kind == "pkg_fn":
            mod = pkg_modules[owner]
            sig = mod["funcs"].get(sym)
            if sig is None:
                missing_funcs.append(fn)
                errors.append(f"python: missing {owner}.{sym} for {fn}")
                continue
            for p in req_params:
                if p not in sig["all_params"]:
                    errors.append(
                        f"python: {owner}.{sym} signature missing parameter {p!r} for {fn}"
                    )
            if ret_sub and ret_sub not in sig["returns"]:
                errors.append(
                    f"python: {owner}.{sym} return annotation {sig['returns']!r} lacks {ret_sub!r} for {fn}"
                )
        elif kind == "pkg_cls":
            cls_name, mem_name = sym.split(".", 1)
            mod = pkg_modules[owner]
            cls = mod["classes"].get(cls_name)
            if cls is None:
                missing_funcs.append(fn)
                errors.append(f"python: missing class {owner}.{cls_name} for {fn}")
                continue
            if mem_name not in cls["methods"] and mem_name not in cls["attrs"]:
                missing_funcs.append(fn)
                errors.append(f"python: missing {owner}.{cls_name}.{mem_name} for {fn}")
                continue

    # 2. High-level package wrappers must also expose batch predict, local/periodic NEB with C parity params
    gp_cls = model_ast["classes"].get("GaussianProcess", {})
    pb_sig = gp_cls.get("methods", {}).get("predict_batch")
    if (
        pb_sig is None
        or "atoms_list" not in pb_sig["all_params"]
        or "with_variance" not in pb_sig["all_params"]
    ):
        errors.append(
            "python: GaussianProcess.predict_batch(atoms_list, *, with_variance=...) missing or incomplete"
        )
    sl_sig = local_ast["funcs"].get("search_local")
    if sl_sig is None or not {
        "oracle",
        "initial",
        "final",
        "n_images",
        "atoms_config",
        "box",
        "config",
        "local_config",
    }.issubset(sl_sig["all_params"]):
        errors.append(
            "python: gpridge.neb._local.search_local missing C-parity parameters (atoms_config, box, local_config)"
        )
    sp_sig = local_ast["funcs"].get("search_periodic")
    if sp_sig is None or not {
        "oracle",
        "initial",
        "final",
        "n_images",
        "atoms_config",
        "box",
        "periodic_config",
        "local_config",
    }.issubset(sp_sig["all_params"]):
        errors.append(
            "python: gpridge.neb._local.search_periodic missing or lacks C-parity parameters"
        )

    # 3. Verify ownership & status-code contracts in _core.cpp and errors.py
    errors_src = errors_py_path.read_text(encoding="utf-8")
    for status_enum_val in [k for k, _ in spec["enums"].get("gpr_status_t", [])]:
        if status_enum_val != "GPR_SUCCESS":
            # Every GPR_ERR_* must have a GPRidgeError subclass mapped in _BY_STATUS
            if not re.search(
                rf'status_name\s*=\s*"{re.escape(status_enum_val)}"', errors_src
            ):
                errors.append(
                    f"python: errors.py missing GPRidgeError subclass for {status_enum_val}"
                )
    if "def status_name(" not in errors_src:
        errors.append("python: errors.py missing status_name() helper")
    if "OracleError" not in core_cpp:
        errors.append("python: _core.cpp does not map oracle failures to OracleError")

    # Ownership checks: no raw stack vector pointer passed to nb::ndarray without owner/copy
    if re.search(
        r"nb::ndarray<[^>]+>\s*\(\s*\w+\.data\(\)\s*,",
        cpp_bindings["mod_funcs"].get("_test_force_call", "") + core_cpp,
    ):
        # Specifically disallow raw local vector `.data()` in call_wrapper_force*
        for helper_name in (
            "call_wrapper_force",
            "call_wrapper_force_with_uncertainty",
        ):
            hm = re.search(
                rf"{helper_name}\([^)]*\)\s*\{{(.*?)\n\}}", core_cpp, re.DOTALL
            )
            if (
                hm
                and "std::vector<double> forces" in hm.group(1)
                and "forces.data()" in hm.group(1)
            ):
                errors.append(
                    f"python: ownership bug in _core.cpp {helper_name}: returns nb::ndarray over stack std::vector"
                )

    gp_cpp = cpp_bindings["classes"].get("GaussianProcessRegression", "")
    alpha_body = _cpp_class_member_body(gp_cpp, "get_alpha") or ""
    if "nb::rv_policy::copy" not in alpha_body:
        errors.append(
            "python: _core.cpp GaussianProcessRegression.get_alpha must use nb::rv_policy::copy"
        )
    for ref_owner, ref_member in (
        ("NEBPath", "image"),
        ("GPNEBResult", "path"),
        ("AtomicDimer", "get_gpr_model"),
    ):
        rb = (
            _cpp_class_member_body(
                cpp_bindings["classes"].get(ref_owner, ""), ref_member
            )
            or ""
        )
        if "nb::rv_policy::reference_internal" not in rb:
            errors.append(
                f"python: _core.cpp {ref_owner}.{ref_member} must use nb::rv_policy::reference_internal"
            )

    # 4. Enum value mappings checked against AST enum classes / _core.cpp nb::enum_
    py_enum_contracts: dict[str, tuple[str, str]] = {
        "GPR_SUCCESS": ("errors", "GPRidgeError"),
        "GPR_ERR_NULL_HANDLE": ("errors", "NullHandleError"),
        "GPR_ERR_INVALID_ARG": ("errors", "InvalidArgumentError"),
        "GPR_ERR_NOT_TRAINED": ("errors", "NotTrainedError"),
        "GPR_ERR_ALLOC": ("errors", "AllocationError"),
        "GPR_ERR_CHOLESKY": ("errors", "CholeskyError"),
        "GPR_ERR_OPTIMIZER": ("errors", "OptimizerError"),
        "GPR_ERR_NOT_CONVERGED": ("errors", "NotConvergedError"),
        "GPR_ERR_SIZE_LIMIT": ("errors", "SizeLimitError"),
        "GPR_ERR_ORACLE": ("errors", "OracleError"),
        "GPR_ERR_UNSUPPORTED": ("errors", "UnsupportedError"),
        "GPR_ERR_ABI": ("errors", "ABIError"),
        "GPR_ERR_OUT_OF_SUPPORT": ("errors", "OutOfSupportError"),
        "GPR_ERR_UNIT_MISMATCH": ("errors", "UnitMismatchError"),
        "GPR_ERR_INTERNAL": ("errors", "InternalError"),
        "GPR_OPT_SCG": ("core_enum", "OptimizationAlgorithms.SCG_opt"),
        "GPR_OPT_FACTORIZED": ("core_enum", "OptimizationAlgorithms.INLA_opt"),
        "GPR_HSSVD_BACKEND_DEFAULT": ("core_enum", "HssvdBackend.Default"),
        "GPR_HSSVD_BACKEND_HSSVD": ("core_enum", "HssvdBackend.Hssvd"),
        "GPR_HSSVD_BACKEND_CHOLESKY": ("core_enum", "HssvdBackend.Cholesky"),
        "GPR_NEB_STANDARD": ("core_enum", "NEBMode.Standard"),
        "GPR_NEB_AIE": ("core_enum", "NEBMode.AIE"),
        "GPR_NEB_OIE": ("core_enum", "NEBMode.OIE"),
        "GPR_NEB_GP_AIE": ("core_enum", "NEBMode.GP_AIE"),
        "GPR_NEB_GP_OIE": ("core_enum", "NEBMode.GP_OIE"),
        "GPR_NEB_GP_LOCAL": ("core_enum", "NEBMode.GP_LOCAL"),
        "GPR_ACQ_MAX_VARIANCE": ("core_enum", "AcquisitionType.MaxVariance"),
        "GPR_ACQ_MAX_FORCE": ("core_enum", "AcquisitionType.MaxForce"),
        "GPR_ACQ_UCB": ("core_enum", "AcquisitionType.UCB"),
        "GPR_ACQ_THOMPSON": ("core_enum", "AcquisitionType.ThompsonSampling"),
        "GPR_ACQ_IMSPE": ("core_enum", "AcquisitionType.IMSPE"),
        "GPR_ACQ_EI": ("core_enum", "AcquisitionType.ExpectedImprovement"),
        "GPR_ACQ_PRIORITY_CASCADE": ("core_enum", "AcquisitionType.PriorityCascade"),
        "GPR_ACQ_TPE": ("core_enum", "AcquisitionType.TPE"),
        "GPR_ACQ_PSBAX": ("core_enum", "AcquisitionType.PSBAX"),
        "GPR_NORM_L2": ("core_enum", "ConvergenceNorm.L2"),
        "GPR_NORM_LINF": ("core_enum", "ConvergenceNorm.LINF"),
        "GPR_NORM_MAX_ATOM": ("core_enum", "ConvergenceNorm.MAX_FORCE_ON_ATOM"),
        "GPR_DIST_MAX_1D_LOG": ("core_enum", "DistanceMetricType.MAX_1D_LOG"),
        "GPR_DIST_RMSD": ("core_enum", "DistanceMetricType.RMSD"),
        "GPR_DIST_EMD": ("core_enum", "DistanceMetricType.EMD"),
        "GPR_MODEL_GP": ("core_cls_name", "GaussianProcessRegression"),
        "GPR_MODEL_TP": ("core_cls_name", "StudentTProcessRegression"),
        "GPR_BQ_KERNEL_SE": ("core_enum", "BQKernel.SE"),
        "GPR_BQ_KERNEL_MATERN32_PRODUCT": ("core_enum", "BQKernel.Matern32Product"),
        "GPR_BQ_KERNEL_MATERN52_PRODUCT": ("core_enum", "BQKernel.Matern52Product"),
        "GPR_BQ_KERNEL_MATERN32_ISOTROPIC": ("core_enum", "BQKernel.Matern32Isotropic"),
        "GPR_BQ_KERNEL_MATERN52_ISOTROPIC": ("core_enum", "BQKernel.Matern52Isotropic"),
        "GPR_BQ_HYPER_FIXED": ("core_enum", "BQHyperMode.Fixed"),
        "GPR_BQ_HYPER_ML": ("core_enum", "BQHyperMode.ML"),
        "GPR_BQ_HYPER_MAP": ("core_enum", "BQHyperMode.MAP"),
        "GPR_BQ_HYPER_TP_MARGINAL": ("core_enum", "BQHyperMode.TPMarginal"),
        "GPR_BQ_HYPER_MARGINALIZED": ("core_enum", "BQHyperMode.Marginalized"),
        "GPR_BQ_MEASURE_LEBESGUE_BOX": ("core_enum", "BQMeasure.LebesgueBox"),
        "GPR_BQ_MEASURE_UNIFORM_BOX": ("core_enum", "BQMeasure.UniformBox"),
        "GPR_BQ_MEASURE_GAUSSIAN": ("core_enum", "BQMeasure.Gaussian"),
        "GPR_BQ_BASIS_FOLLOW_CONFIG": ("core_enum", "BQBasis.FollowConfig"),
        "GPR_BQ_BASIS_NONE": ("core_enum", "BQBasis.None_"),
        "GPR_BQ_BASIS_CONSTANT": ("core_enum", "BQBasis.Constant"),
        "GPR_BQ_BASIS_AFFINE": ("core_enum", "BQBasis.Affine"),
        "GPR_PSEARCH_AXIS_LINEAR": ("core_enum", "PsearchAxis.Linear"),
        "GPR_PSEARCH_AXIS_LOG": ("core_enum", "PsearchAxis.Log"),
        "GPR_PSEARCH_AXIS_INTEGER": ("core_enum", "PsearchAxis.Integer"),
        "GPR_UQ_MAP": ("core_enum", "UncertaintyMode.MAP"),
        "GPR_UQ_BMA": ("core_enum", "UncertaintyMode.BMA"),
        "GPR_UQ_LAPLACE": ("core_enum", "UncertaintyMode.LAPLACE"),
        "GPR_UQ_EB": ("core_enum", "UncertaintyMode.EB"),
        "GPR_UQ_SVGD": ("core_enum", "UncertaintyMode.SVGD"),
        "GPR_UQ_LAPLACE_SLICE": ("core_enum", "UncertaintyMode.LAPLACE_SLICE"),
        "GPR_HOPT_SCG": ("core_enum", "HyperparameterOptimizationMode.SCG"),
        "GPR_HOPT_INLA": ("core_enum", "HyperparameterOptimizationMode.INLA"),
        "GPR_HOPT_MAP_LBFGS": (
            "core_enum",
            "HyperparameterOptimizationMode.MAP_LBFGS",
        ),
        "GPR_HOPT_RGMIN_SCG": (
            "core_enum",
            "HyperparameterOptimizationMode.RGMIN_SCG",
        ),
        "GPR_HOPT_RGMIN_OPT": (
            "core_enum",
            "HyperparameterOptimizationMode.RGMIN_OPT",
        ),
        "GPR_HOBJ_NLML": ("core_enum", "HyperparameterObjectiveMode.NLML"),
        "GPR_HOBJ_LOO": ("core_enum", "HyperparameterObjectiveMode.LOO"),
        "GPR_PERIODIC_BAND_LINEAR": ("core_enum", "PeriodicBandInitial.Linear"),
        "GPR_PERIODIC_BAND_IDPP": ("core_enum", "PeriodicBandInitial.Idpp"),
        "GPR_PERIODIC_BAND_SIDPP": ("core_enum", "PeriodicBandInitial.Sidpp"),
        "GPR_DIMER_STOP_UNSPECIFIED": ("dimer_reason", "unspecified"),
        "GPR_DIMER_STOP_FORCE_CONVERGED": ("dimer_reason", "force_converged"),
        "GPR_DIMER_STOP_MEASURED_NON_DESCENT": ("dimer_reason", "measured_non_descent"),
        "GPR_DIMER_STOP_DEGENERATE_PROBE": ("dimer_reason", "degenerate_probe"),
        "GPR_DIMER_STOP_UNINFORMATIVE_ROTATION": (
            "dimer_reason",
            "uninformative_rotation",
        ),
        "GPR_DIMER_STOP_ALIGNMENT_LOSS": ("dimer_reason", "alignment_loss"),
        "GPR_DIMER_STOP_ITERATION_BUDGET": ("dimer_reason", "iteration_budget"),
        "GPR_DIMER_STOP_INTERATOMIC_COLLAPSE": ("dimer_reason", "interatomic_collapse"),
        "GPR_DIMER_STOP_INVALID_ATOMS": ("dimer_reason", "invalid_atoms_configuration"),
        "GPR_DIMER_STOP_ORACLE_BUDGET": ("dimer_reason", "oracle_budget"),
        "GPR_DIMER_STOP_INVALID_PARAMETERS": ("dimer_reason", "invalid_parameters"),
        "GPR_DIMER_STOP_MEASURED_INDEX_ZERO": ("dimer_reason", "measured_index_zero"),
        "GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP": (
            "dimer_reason",
            "uncertified_force_stop",
        ),
        "GPR_NEB_NOT_CONVERGED": ("neb_status", "not_converged"),
        "GPR_NEB_FORCE_TOLERANCE": ("neb_status", "force_tolerance"),
        "GPR_NEB_MODEL_NOISE_FLOOR": ("neb_status", "model_noise_floor"),
        "GPR_ENERGY_UNIT_NATIVE": ("core_enum", "EnergyUnit.NATIVE"),
        "GPR_ENERGY_UNIT_EV": ("core_enum", "EnergyUnit.EV"),
        "GPR_ENERGY_UNIT_HARTREE": ("core_enum", "EnergyUnit.HARTREE"),
        "GPR_ENERGY_UNIT_KCAL_PER_MOL": ("core_enum", "EnergyUnit.KCAL_PER_MOL"),
        "GPR_ENERGY_UNIT_KJ_PER_MOL": ("core_enum", "EnergyUnit.KJ_PER_MOL"),
        "GPR_LENGTH_UNIT_NATIVE": ("core_enum", "LengthUnit.NATIVE"),
        "GPR_LENGTH_UNIT_ANGSTROM": ("core_enum", "LengthUnit.ANGSTROM"),
        "GPR_LENGTH_UNIT_BOHR": ("core_enum", "LengthUnit.BOHR"),
        "GPR_LENGTH_UNIT_NANOMETER": ("core_enum", "LengthUnit.NANOMETER"),
        "GPR_HTST_REFINED": ("core_enum", "HtstMode.REFINED"),
        "GPR_HTST_MEASURED": ("core_enum", "HtstMode.MEASURED"),
        "GPR_HTST_SURROGATE": ("core_enum", "HtstMode.SURROGATE"),
        "GPR_HTST_MINIMUM": ("core_enum", "HtstKind.MINIMUM"),
        "GPR_HTST_SADDLE": ("core_enum", "HtstKind.SADDLE"),
        "GPR_HTST_OK": ("core_enum", "HtstStatus.OK"),
        "GPR_HTST_NOT_CONVERGED": ("core_enum", "HtstStatus.NOT_CONVERGED"),
        "GPR_HTST_WRONG_INDEX": ("core_enum", "HtstStatus.WRONG_INDEX"),
        "GPR_HTST_UNAVAILABLE": ("core_enum", "HtstStatus.UNAVAILABLE"),
        "GPR_HTST_SOURCE_REFINED": ("core_enum", "HtstSource.REFINED"),
        "GPR_HTST_SOURCE_MEASURED": ("core_enum", "HtstSource.MEASURED"),
        "GPR_HTST_SOURCE_STENCIL": ("core_enum", "HtstSource.STENCIL"),
        "GPR_HTST_SOURCE_SURROGATE": ("core_enum", "HtstSource.SURROGATE"),
        "GPR_HTST_SOURCE_CONDITIONED": ("core_enum", "HtstSource.CONDITIONED"),
        "GPR_HTST_REACTANT": ("core_enum", "HtstPoint.REACTANT"),
        "GPR_HTST_TRANSITION": ("core_enum", "HtstPoint.TRANSITION"),
        "GPR_HTST_PRODUCT": ("core_enum", "HtstPoint.PRODUCT"),
    }
    dimer_reason_body = (
        _cpp_class_member_body(
            cpp_bindings["classes"].get("AtomicDimer", ""), "get_termination_reason"
        )
        or ""
    )
    neb_status_body = (
        _cpp_class_member_body(
            cpp_bindings["classes"].get("GPNEBResult", ""), "convergence_status"
        )
        or ""
    )
    missing_enums = []
    for items in spec["enums"].values():
        for k, _ in items:
            entry = py_enum_contracts.get(k)
            if entry is None:
                missing_enums.append(k)
                errors.append(f"python: unmapped enum value {k}")
                continue
            ekind, eval_target = entry
            if ekind == "errors":
                if eval_target not in errors_ast["classes"]:
                    missing_enums.append(k)
                    errors.append(f"python: missing error class {eval_target} for {k}")
            elif ekind == "core_enum":
                ename, emem = eval_target.split(".", 1)
                if emem not in cpp_bindings["enums"].get(
                    ename, set()
                ) or emem not in pyi_ast["enums"].get(ename, set()):
                    missing_enums.append(k)
                    errors.append(
                        f"python: missing enum member {ename}.{emem} in _core.cpp/_core.pyi for {k}"
                    )
            elif ekind == "core_cls_name":
                if (
                    eval_target not in cpp_bindings["classes"]
                    or eval_target not in pyi_ast["classes"]
                ):
                    missing_enums.append(k)
                    errors.append(f"python: missing class {eval_target} for {k}")
            elif ekind == "dimer_reason":
                if f'"{eval_target}"' not in dimer_reason_body:
                    missing_enums.append(k)
                    errors.append(
                        f"python: AtomicDimer.get_termination_reason missing {eval_target!r} for {k}"
                    )
            elif ekind == "neb_status":
                if f'"{eval_target}"' not in neb_status_body:
                    missing_enums.append(k)
                    errors.append(
                        f"python: GPNEBResult.convergence_status missing {eval_target!r} for {k}"
                    )

    # 5. Verify all 12 C structs & their fields against AST / _core.cpp bindings
    struct_field_checks: list[tuple[str, str, set[str]]] = [
        (
            "gpr_rff_selection_t",
            "RFFFeatureSelection",
            {
                f
                for f in spec["structs"].get("gpr_rff_selection_t", [])
                if f != "automatic"
            },
        ),
        (
            "gpr_noise_floor_report_t",
            "NoiseFloorReport",
            set(spec["structs"].get("gpr_noise_floor_report_t", [])),
        ),
        (
            "gpr_minimize_config_t",
            "MinimizationConfig",
            set(spec["structs"].get("gpr_minimize_config_t", [])),
        ),
        (
            "gpr_local_band_config_t",
            "LocalBandConfig",
            set(spec["structs"].get("gpr_local_band_config_t", [])),
        ),
        (
            "gpr_periodic_band_config_t",
            "PeriodicBandConfig",
            set(spec["structs"].get("gpr_periodic_band_config_t", [])),
        ),
        (
            "gpr_ocineb_config_t",
            "OCINEBConfig",
            {f for f in spec["structs"].get("gpr_ocineb_config_t", [])},
        ),
        (
            "gpr_bq_config_t",
            "BQConfig",
            set(spec["structs"].get("gpr_bq_config_t", [])),
        ),
        (
            "gpr_bq_integral_report_t",
            "BQIntegralReport",
            set(spec["structs"].get("gpr_bq_integral_report_t", [])),
        ),
        (
            "gpr_bq_uncertainty_t",
            "BQUncertainty",
            set(spec["structs"].get("gpr_bq_uncertainty_t", [])),
        ),
        (
            "gpr_derivative_options_t",
            "DerivativeOptions",
            set(spec["structs"].get("gpr_derivative_options_t", [])),
        ),
        (
            "gpr_derivative_report_t",
            "DerivativeReport",
            set(spec["structs"].get("gpr_derivative_report_t", [])),
        ),
        (
            "gpr_htst_options_t",
            "HtstOptions",
            set(spec["structs"].get("gpr_htst_options_t", [])),
        ),
        (
            "gpr_htst_half_t",
            "HtstHalf",
            set(spec["structs"].get("gpr_htst_half_t", [])),
        ),
        (
            "gpr_fes_config_t",
            "FESConfig",
            set(spec["structs"].get("gpr_fes_config_t", [])),
        ),
        (
            "gpr_fes_rate_config_t",
            "FESRateConfig",
            set(spec["structs"].get("gpr_fes_rate_config_t", [])),
        ),
        (
            "gpr_fes_rate_report_t",
            "FESRateReport",
            set(spec["structs"].get("gpr_fes_rate_report_t", [])),
        ),
    ]
    checked_structs = 0
    for c_struct, py_cls, fields in struct_field_checks:
        pyi_cls = pyi_ast["classes"].get(py_cls)
        cpp_cls = cpp_bindings["classes"].get(py_cls, "")
        if pyi_cls is None or not cpp_cls:
            errors.append(f"python: missing struct class {py_cls} for {c_struct}")
            continue
        cls_ok = True
        for fld in sorted(fields):
            if fld not in pyi_cls["attrs"]:
                cls_ok = False
                errors.append(
                    f"python: _core.pyi {py_cls} missing field {fld} (from {c_struct})"
                )
            if _cpp_class_member_body(cpp_cls, fld) is None:
                cls_ok = False
                errors.append(
                    f"python: _core.cpp {py_cls} missing binding for field {fld} (from {c_struct})"
                )
        if cls_ok:
            checked_structs += 1

    # Also verify struct drift detection when arbitrary fields are added to spec["structs"]
    known_struct_py_map: dict[str, dict[str, str]] = {
        "gpr_atoms_config_t": {
            "n_atoms_total": "AtomsConfiguration",
            "is_frozen": "is_frozen",
            "atom_types": "initialize_atoms_config",
            "atomic_nrs": "atomic_nrs",
            "positions": "positions",
            "actdist_fro": "initialize_atoms_config",
        },
        "gpr_model_config_t": {
            "sigma2": "get_sigma2",
            "jitter_sigma2": "get_jitter",
            "magn_sigma2": "get_magn_sigma2",
            "const_sigma2": "default_gpr_parameters",
            "prior_mu": "PriorBase",
            "prior_nu": "PriorBase",
            "prior_s2": "PriorBase",
            "optim_alg": "OptimizationAlgorithms",
            "max_iter": "fit_iterations",
            "tol_func": "default_gpr_parameters",
            "tol_sol": "default_gpr_parameters",
            "report_level": "default_gpr_parameters",
            "tp_hyperprior_a": "get_hyperprior_a",
            "tp_hyperprior_b": "get_hyperprior_b",
            "use_zbl_prior_mean": "set_use_zbl_prior_mean",
            "use_ff_prior_mean": "set_use_ff_prior_mean",
            "use_hssvd_backend": "set_hssvd_backend",
        },
        "gpr_dimer_config_t": {
            "dimer_sep": "canonical_dimer_parameters",
            "T_dimer": "canonical_dimer_parameters",
            "conv_norm": "ConvergenceNorm",
            "T_anglerot_init": "canonical_dimer_parameters",
            "num_iter_initrot": "canonical_dimer_parameters",
            "T_anglerot_gp": "canonical_dimer_parameters",
            "num_iter_rot_gp": "canonical_dimer_parameters",
            "initrot_nogp": "default_parameters",
            "step_length": "default_parameters",
            "max_step_length": "default_parameters",
            "disp_max": "canonical_dimer_parameters",
            "ratio_at_limit": "canonical_dimer_parameters",
            "num_bigiter": "canonical_dimer_parameters",
            "num_iter": "canonical_dimer_parameters",
            "num_bigiter_initloc": "default_parameters",
            "num_bigiter_initparam": "default_parameters",
            "islarge_num_iter": "canonical_dimer_parameters",
            "eval_image1": "default_parameters",
            "divisor_T_dimer_gp": "canonical_dimer_parameters",
            "use_prune": "canonical_dimer_parameters",
            "start_prune_at": "canonical_dimer_parameters",
            "nprune_vals": "canonical_dimer_parameters",
            "prune_threshold": "canonical_dimer_parameters",
            "cell": "default_parameters",
            "gp_sigma2": "default_parameters",
            "gp_jitter": "default_parameters",
            "gp_max_iter": "default_parameters",
            "uncertainty_mode": "UncertaintyMode",
            "variance_accept_tau": "dimer_variance_tau_abs",
            "variance_accept_tau_relative": "dimer_variance_tau_rel",
            "use_psis_laplace": "set_use_psis_laplace",
            "use_psis_deterministic": "set_use_psis_deterministic_grid",
            "use_delta_method": "set_use_delta_method",
            "use_zbl_prior_mean": "set_use_zbl_prior_mean",
            "report_level": "canonical_dimer_parameters",
            "es_use_adaptive_threshold": "default_parameters",
            "es_threshold": "default_parameters",
            "es_adaptive_A": "default_parameters",
            "es_adaptive_floor": "default_parameters",
            "es_t_min": "default_parameters",
            "es_delta_explore": "default_parameters",
            "es_half_life": "default_parameters",
            "use_ff_prior_mean": "set_use_ff_prior_mean",
            "vibrational_stencil": "set_vibrational_stencil",
        },
        "gpr_neb_config_t": {f: f for f in spec["structs"].get("gpr_neb_config_t", [])}
        | {
            "use_zbl_prior_mean": "set_use_zbl_prior_mean",
            "use_ff_prior_mean": "set_use_ff_prior_mean",
        },
        "gpr_marginal_likelihood_report_t": {
            "objective": "train_marginal_likelihood",
            "log_determinant": "train_marginal_likelihood",
            "quadratic": "train_marginal_likelihood",
            "signal_variance": "train_marginal_likelihood",
            "noise_variance": "train_marginal_likelihood",
            "n_lengthscales": "train_marginal_likelihood",
            "optimizer_iterations": "train_marginal_likelihood",
        },
        "gpr_calibration_report_t": {
            "components": "calibrate_forces",
            "nominal_probability": "calibrate_forces",
            "empirical_coverage": "calibrate_forces",
            "calibrated_coverage": "calibrate_forces",
            "posterior_variance_scale": "calibrate_forces",
            "calibration_scale": "calibrate_forces",
            "mean_standardized_residual": "calibrate_forces",
            "rms_standardized_residual": "calibrate_forces",
            "mean_log_predictive_density": "calibrate_forces",
        },
        "gpr_dimer_report_t": {
            "struct_size": "AtomicDimer",
            "converged": "get_converged",
            "stop": "get_termination_reason",
            "curvature": "get_final_curvature",
            "final_force_norm": "get_final_gradient_at_mid_point",
            "n_force_calls": "get_total_force_calls",
            "n_gp_calls": "get_total_gpr_force_calls",
            "n_iterations": "get_iterations",
            "max_oracle_calls": "set_max_oracle_calls",
            "energy_zero_level": "get_energy_zero_level",
            "certificate_step": "neb_request_index_certificate",
            "n_certificate_calls": "get_force_stop_certificate_calls",
            "certified": "get_force_stop_certified",
        },
        "gpr_neb_report_t": {
            "struct_size": "GPNEBResult",
            "converged": "converged",
            "convergence_status": "convergence_status",
            "gp_used": "GPNEBResult",
            "max_energy_image": "max_energy_image",
            "oracle_calls": "oracle_calls",
            "oracle_calls_to_convergence": "oracle_calls_to_convergence",
            "callback_calls": "oracle_calls",
            "outer_iterations": "outer_iterations",
            "hyperparameter_refits": "GPNEBResult",
            "barrier": "barrier_energy",
            "reverse_barrier": "reverse_barrier_energy",
            "dimer_ran": "dimer_ran",
            "dimer_converged": "dimer_converged",
            "dimer_oracle_calls": "dimer_oracle_calls",
            "mmf_bursts": "mmf_bursts",
            "certified": "certified",
            "index": "index",
            "n_certificate_calls": "n_certificate_calls",
            "prior_observations": "prior_observations",
        },
        "gpr_lj_params_t": {
            "n_atoms": "n_atoms",
            "epsilon": "epsilon",
            "sigma": "sigma",
        },
        "gpr_bq_loo_report_t": {
            "summary": "calibrate_loo_scores",
            "z_score_count": "calibrate_loo_scores",
        },
        "gpr_bq_fit_report_t": {
            "objective": "fit_hyperparameters",
            "log_determinant": "fit_hyperparameters",
            "quadratic": "fit_hyperparameters",
            "signal_variance": "fit_hyperparameters",
            "noise_variance": "fit_hyperparameters",
            "n_lengthscales": "fit_hyperparameters",
            "optimizer_iterations": "fit_hyperparameters",
            "failed_trials": "fit_hyperparameters",
        },
        "gpr_training_config_t": {
            "struct_size": "AtomicDimer",
            "max_observations": "max_observations",
            "retain_rows": "set_training_policy",
            "retain_user_data": "set_training_policy",
        },
    }
    py_all_symbols = (
        set(pyi_ast["funcs"])
        | set(pyi_ast["classes"])
        | set(pyi_ast["enums"])
        | set().union(
            *(c["attrs"] | set(c["methods"]) for c in pyi_ast["classes"].values())
        )
        | set().union(*(c["all_params"] for c in pyi_ast["funcs"].values()))
        | set(api_ast["funcs"])
    )
    for st_name, c_fields in spec["structs"].items():
        if st_name in {s for s, _, _ in struct_field_checks}:
            continue
        fmap = known_struct_py_map.get(st_name, {})
        st_ok = True
        for fld in c_fields:
            target = fmap.get(fld)
            if target is None or target not in py_all_symbols:
                st_ok = False
                errors.append(
                    f"python: missing struct field {st_name}.{fld} (mapped={target!r})"
                )
        if st_ok:
            checked_structs += 1

    # Verify GPNEBResult, OCINEBResult, and AtomicDimer fields
    neb_res_pyi = pyi_ast["classes"].get("GPNEBResult", {}).get("methods", {})
    oci_res_pyi = pyi_ast["classes"].get("OCINEBResult", {}).get("methods", {})
    dimer_pyi = pyi_ast["classes"].get("AtomicDimer", {}).get("methods", {})
    for fld in (
        "certified",
        "index",
        "n_certificate_calls",
        "reverse_barrier_energy",
        "stop_reason",
        "index_checked",
    ):
        if fld not in neb_res_pyi:
            errors.append(f"python: GPNEBResult missing property {fld}")
    for fld in (
        "band_certificate_evaluated",
        "band_certificate_holds",
        "ci_index_evaluated",
        "ci_index_certified",
    ):
        if fld not in oci_res_pyi:
            errors.append(f"python: OCINEBResult missing property {fld}")
    for fld in (
        "get_force_stop_certified",
        "get_force_stop_certificate_calls",
        "set_max_wall_seconds",
    ):
        if fld not in dimer_pyi:
            errors.append(f"python: AtomicDimer missing method {fld}")
    if "WallClockLimit" not in pyi_ast["enums"].get("GPNEBStopReason", set()):
        errors.append("python: GPNEBStopReason missing WallClockLimit")

    return {
        "ok": not errors,
        "functions": f"{len(spec['functions']) - len(missing_funcs)}/{len(spec['functions'])}",
        "enums": f"{sum(len(v) for v in spec['enums'].values()) - len(missing_enums)}/{sum(len(v) for v in spec['enums'].values())}",
        "structs": f"{checked_structs}/{len(spec['structs'])} structs (AST + _core.cpp + _core.pyi)",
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
