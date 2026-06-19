"""Expand compact Elja benchmark suite declarations."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any


def _restriction_names(value: Any) -> list[str]:
    if value is None or value is False:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def _extend_restrict_systems(cfg: MutableMapping[str, Any], generated: list[str]) -> None:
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


def _baker_variants(spec: MutableMapping[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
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
    generated: list[str] = []
    for _variant_name, prefix, variant in variants:
        for label in spec.get("labels", []):
            sysname = f"{prefix}_{label}"
            systems[sysname] = {
                "kind": "neb",
                "reactant": f"../baker_neb_fixtures/{label}/reactant.con",
                "product": f"../baker_neb_fixtures/{label}/product.con",
                "nimages": int(variant.get("nimages", spec.get("nimages", 18))),
                "converged_force": float(
                    variant.get("converged_force", spec.get("converged_force", 0.0514221))
                ),
                "max_iterations": int(
                    variant.get("max_iterations", spec.get("max_iterations", 1000))
                ),
                "idpp": bool(variant.get("idpp", spec.get("idpp", True))),
                "sidpp": bool(variant.get("sidpp", spec.get("sidpp", True))),
                "sidpp_geodesic": bool(
                    variant.get("sidpp_geodesic", spec.get("sidpp_geodesic", False))
                ),
                "geometric_spring": bool(
                    variant.get(
                        "geometric_spring", spec.get("geometric_spring", False)
                    )
                ),
                "use_mmf": bool(variant.get("use_mmf", spec.get("use_mmf", True))),
                "potential": variant.get("potential", potential),
                "model": variant.get("model", model),
            }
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
    generated: list[str] = []

    for spin in ("singlet", "doublet"):
        count = int(spin_counts.get(spin, spec.get(spin, 0)))
        for i in range(count):
            idx = f"{i:03d}"
            sysname = f"hermes_{spin}_{idx}"
            systems[sysname] = {
                "kind": "dimer",
                "pos": f"../hermes_dimer_fixtures/{spin}/{idx}/pos.con",
                "orient": f"../hermes_dimer_fixtures/{spin}/{idx}/direction.dat",
                "config_bin": f"../hermes_dimer_fixtures/{spin}/{idx}/params.bin",
                "potential": potential,
                "model": model,
                "convergence_force_norm": convergence_force_norm,
            }
            generated.append(sysname)

    if spec.get("restrict_systems", True):
        _extend_restrict_systems(cfg, generated)
    return generated
