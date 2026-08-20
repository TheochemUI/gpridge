"""Expand compact Elja benchmark suite declarations."""

from __future__ import annotations

import csv
import math
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any


def _restriction_names(value: Any) -> list[str]:
    if value is None or value is False:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def _extend_restrict_systems(
    cfg: MutableMapping[str, Any], generated: list[str]
) -> None:
    if not generated:
        return
    seen: set[str] = set()
    merged: list[str] = []
    for name in [*_restriction_names(cfg.get("restrict_systems")), *generated]:
        if name in seen:
            continue
        seen.add(name)
        merged.append(name)
    cfg["restrict_systems"] = merged


def _baker_variants(
    spec: MutableMapping[str, Any],
) -> list[tuple[str, str, dict[str, Any]]]:
    variants = spec.get("variants")
    if not variants:
        return [("default", "baker", {"use_mmf": spec.get("use_mmf", True)})]
    if isinstance(variants, MutableMapping):
        out: list[tuple[str, str, dict[str, Any]]] = []
        for name, raw in variants.items():
            variant = dict(raw or {})
            prefix = str(variant.get("prefix", f"baker_{name}"))
            out.append((str(name), prefix, variant))
        return out
    out = []
    for raw in variants:
        variant = dict(raw or {})
        name = str(variant.get("name", variant.get("prefix", "variant")))
        prefix = str(variant.get("prefix", f"baker_{name}"))
        out.append((name, prefix, variant))
    return out


def _resolve_path(raw: Any) -> Path:
    path = Path(str(raw))
    return path if path.is_absolute() else Path.cwd() / path


def _finite_float(raw: Any) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _strict_call_ceiling(raw: Any) -> int | None:
    value = _finite_float(raw)
    if value is None:
        return None
    calls = int(value)
    if calls <= 0:
        return None
    return calls - 1


def _baseline_parity_from_row(
    row: dict[str, str],
    calls_column: str,
    time_column: str | None,
) -> dict[str, Any]:
    parity: dict[str, Any] = {}
    call_ceiling = _strict_call_ceiling(row.get(calls_column))
    if call_ceiling is not None:
        parity["max_evals"] = call_ceiling
        parity["max_accurate_calls"] = call_ceiling
    if time_column:
        wall = _finite_float(row.get(time_column))
        if wall is not None:
            parity["max_internal_wall_s"] = wall
    return parity


def _read_csv_rows(path: Any) -> list[dict[str, str]]:
    with _resolve_path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _load_baker_baseline_parity(
    spec: MutableMapping[str, Any],
) -> dict[str, dict[str, Any]]:
    path = spec.get("baseline_csv")
    if not path:
        return {}
    calls_column = str(spec.get("baseline_calls_column", "Calls_MMF"))
    time_column = spec.get("baseline_time_column")
    rows = _read_csv_rows(path)
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        label = str(row.get("System", "")).strip()
        if not label:
            continue
        parity = _baseline_parity_from_row(
            row, calls_column, str(time_column) if time_column else None
        )
        if parity:
            out[label] = parity
    return out


def _load_hermes_baseline_parity(
    primary_path: Any,
    fallback_path: Any | None,
    time_column: Any | None,
) -> dict[tuple[str, str], dict[str, Any]]:
    primary_rows = _read_csv_rows(primary_path) if primary_path else []
    fallback_rows = _read_csv_rows(fallback_path) if fallback_path else []
    out: dict[tuple[str, str], dict[str, Any]] = {}

    def spin_key(raw: Any) -> str:
        spin = str(raw).strip()
        if spin.endswith("s"):
            spin = spin[:-1]
        return spin

    def ingest(rows: list[dict[str, str]], *, require_success: bool) -> None:
        for row in rows:
            if require_success and str(row.get("success", "")).lower() != "true":
                continue
            idx = str(row.get("mol_id", "")).strip()
            spin = spin_key(row.get("spin", ""))
            if not idx or spin not in {"singlet", "doublet"}:
                continue
            key = (spin, idx)
            if key in out:
                continue
            parity = _baseline_parity_from_row(
                row, "pes_calls", str(time_column) if time_column else None
            )
            if parity:
                out[key] = parity

    ingest(primary_rows, require_success=True)
    ingest(fallback_rows, require_success=False)
    return out


def suite_slot(cfg: MutableMapping[str, Any], system: str, kind: str) -> int:
    system_kind = cfg["systems"][system].get("kind", "dimer")
    return 1 if system_kind == kind else 0


def materialize_generated_baker_systems(cfg: MutableMapping[str, Any]) -> list[str]:
    """Expand compact Baker NEB matrix declarations into systems."""
    spec = cfg.get("generated_baker_systems")
    if not isinstance(spec, dict):
        return []

    systems = cfg.setdefault("systems", {})
    potential = spec.get("potential", "metatomic")
    # pet-mad-s, not the distilled xs: the xs PES is too rough for the
    # GP-OIE surrogate to relax against, so the baker NEB band drifts
    # without converging (baker_01/02/08 timed out at xs; all converge
    # to the eOn PET-MAD-S reference on pet-mad-s with the same config).
    model = spec.get("model", "bench_data/petmad/pet-mad-s-v1.5.0.pt")
    variants = _baker_variants(spec)
    baseline_parity = _load_baker_baseline_parity(spec)
    generated: list[str] = []
    for _variant_name, prefix, variant in variants:
        for label in spec.get("labels", []):
            sysname = f"{prefix}_{label}"
            system = {
                "kind": "neb",
                "baker_label": label,
                "reactant": f"bench_data/baker/endpoints/{label}/reactant.con",
                "product": f"bench_data/baker/endpoints/{label}/product.con",
                "nimages": int(variant.get("nimages", spec.get("nimages", 18))),
                "converged_force": float(
                    variant.get(
                        "converged_force", spec.get("converged_force", 0.0514221)
                    )
                ),
                "max_iterations": int(
                    variant.get("max_iterations", spec.get("max_iterations", 1000))
                ),
                "idpp": bool(variant.get("idpp", spec.get("idpp", True))),
                "sidpp": bool(variant.get("sidpp", spec.get("sidpp", True))),
                "sidpp_geodesic": bool(
                    variant.get("sidpp_geodesic", spec.get("sidpp_geodesic", True))
                ),
                "geometric_spring": bool(
                    variant.get("geometric_spring", spec.get("geometric_spring", False))
                ),
                "use_mmf": bool(variant.get("use_mmf", spec.get("use_mmf", True))),
                "potential": variant.get("potential", potential),
                "model": variant.get("model", model),
            }
            # Optional band-tension overrides: propagate only when set so the
            # NEB sys-args carry the same spring constants the run was tuned
            # with (omitting them silently selects a different saddle).
            for _opt in ("spring_constant", "spring_constant_min"):
                if _opt in variant or _opt in spec:
                    system[_opt] = float(variant.get(_opt, spec.get(_opt)))
            if label in baseline_parity:
                system["parity"] = dict(baseline_parity[label])
            systems[sysname] = system
            generated.append(sysname)

    if spec.get("restrict_systems", True):
        _extend_restrict_systems(cfg, generated)
    return generated


def materialize_generated_hermes_systems(cfg: MutableMapping[str, Any]) -> list[str]:
    """Expand compact Hermes dimer matrix declarations into systems."""
    spec = cfg.get("generated_hermes_systems")
    if not isinstance(spec, dict):
        return []

    systems = cfg.setdefault("systems", {})
    model = spec.get("model", "bench_data/petmad/pet-mad-s-v1.5.0.pt")
    potential = spec.get("potential", "metatomic")
    convergence_force_norm = spec.get("convergence_force_norm", "max_force_on_atom")
    spin_counts = spec.get("spin_counts", {})
    baseline_parity = _load_hermes_baseline_parity(
        spec.get("baseline_csv"),
        spec.get("fallback_baseline_csv"),
        spec.get("baseline_time_column"),
    )
    generated: list[str] = []

    for spin in ("singlet", "doublet"):
        count = int(spin_counts.get(spin, spec.get(spin, 0)))
        for i in range(count):
            idx = f"{i:03d}"
            sysname = f"hermes_{spin}_{idx}"
            system = {
                "kind": "dimer",
                "pos": f"../hermes_dimer_fixtures/{spin}/{idx}/pos.con",
                "orient": f"../hermes_dimer_fixtures/{spin}/{idx}/direction.dat",
                "config_bin": f"../hermes_dimer_fixtures/{spin}/{idx}/params.bin",
                "potential": potential,
                "model": model,
                "convergence_force_norm": convergence_force_norm,
            }
            if (spin, idx) in baseline_parity:
                system["parity"] = dict(baseline_parity[(spin, idx)])
            systems[sysname] = system
            generated.append(sysname)

    if spec.get("restrict_systems", True):
        _extend_restrict_systems(cfg, generated)
    return generated
