#!/usr/bin/env python3
"""Aggregate fw launch summaries into TERRA_BAKER24*.txt lines."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

# Prefer baker_firetasks when FireWorks is installed; fall back to the same
# label list so this script runs without the fireworks package.
try:
    from baker_firetasks import BAKER_LABELS
except ImportError:  # pragma: no cover - optional FW dep
    BAKER_LABELS = [
        "01_hcn",
        "02_hcch",
        "03_h2co",
        "04_ch3o",
        "05_cyclopropyl",
        "06_bicyclobutane",
        "08_formyloxyethyl",
        "09_parentdielsalder",
        "10_tetrazine",
        "11_trans_butadiene",
        "12_ethane_h2_abstraction",
        "13_hf_abstraction",
        "14_vinyl_alcohol",
        "15_hocl",
        "16_h2po4_anion",
        "17_claisen",
        "18_silylene_insertion",
        "19_hnccs",
        "20_hconh3_cation",
        "21_acrolein_rot",
        "22_hconhoh",
        "23_hcn_h2",
        "24_h2cnh",
        "25_hcnh2",
    ]


def default_baker_baseline() -> Path:
    """Locate the versioned PET-MAD Baker reference table."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "bench/elja/baselines/baker_bench.csv"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("bench/elja/baselines/baker_bench.csv")


def default_marks_baseline() -> Path:
    """Locate the versioned Marks--Gomes Baker Table 4 transcription."""
    for parent in Path(__file__).resolve().parents:
        candidate = (
            parent
            / "bench/elja/baselines/marks_gomes_baker_table4.csv"
        )
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "bench/elja/baselines/marks_gomes_baker_table4.csv"
    )


def load_petmad_barrier_references(
    baseline: Path | None = None,
) -> dict[str, dict[str, float]]:
    """Load the independent CI-NEB and MMF barriers from the PET-MAD CSV."""
    path = default_baker_baseline() if baseline is None else baseline
    references: dict[str, dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            label = row["System"]
            if label in references:
                raise ValueError(f"duplicate Baker reference: {label}")
            references[label] = {
                "cineb": float(row["Barrier_CINEB"]),
                "mmf": float(row["Barrier_MMF"]),
            }
    return references


def load_marks_call_references(
    baseline: Path | None = None,
) -> dict[str, int]:
    """Load per-system FSM-RIC total gradient calls from Table 4."""
    path = default_marks_baseline() if baseline is None else baseline
    references: dict[str, int] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            label = row["System"]
            if label in references:
                raise ValueError(f"duplicate Marks--Gomes reference: {label}")
            references[label] = int(row["TOTAL_RIC"])
    return references


def load_baker_acceptance_references(
    baseline: Path | None = None,
    marks_baseline: Path | None = None,
) -> dict[str, dict[str, float | int]]:
    """Load the barrier, wall-time, and gradient-call targets."""
    path = default_baker_baseline() if baseline is None else baseline
    call_references = load_marks_call_references(marks_baseline)
    references: dict[str, dict[str, float | int]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            label = row["System"]
            if label in references:
                raise ValueError(f"duplicate Baker reference: {label}")
            converged_times = [
                float(row[f"Time_{method}"])
                for method in ("CINEB", "MMF")
                if row[f"Term_{method}"] == "GOOD"
            ]
            if not converged_times:
                raise ValueError(f"no converged time reference: {label}")
            if label not in call_references:
                raise ValueError(f"missing Marks--Gomes reference: {label}")
            references[label] = {
                "barrier_cineb": float(row["Barrier_CINEB"]),
                "barrier_mmf": float(row["Barrier_MMF"]),
                "time_target": min(converged_times),
                "calls_target": call_references[label],
            }
    extra_calls = set(call_references) - set(references)
    if extra_calls:
        raise ValueError(
            "Marks--Gomes references without Baker rows: "
            + ", ".join(sorted(extra_calls))
        )
    return references


def class_ok(
    label: str,
    bar: float | None,
    conv: str,
    references: dict[str, dict[str, float]] | None = None,
) -> str:
    if conv != "yes" or bar is None or not math.isfinite(bar):
        return "FAIL" if conv != "yes" else "NOBAR"
    refs = load_petmad_barrier_references() if references is None else references
    ref = refs.get(label)
    if ref is None:
        return "UNK"
    low = min(ref.values())
    high = max(ref.values())
    if float(bar) < low:
        return "LOWER"
    return "HIGHER" if float(bar) > high else "OK"


def barrier_interval_error(
    label: str,
    bar: float | None,
    references: dict[str, dict[str, float]],
) -> float | None:
    if bar is None or not math.isfinite(bar) or label not in references:
        return None
    low = min(references[label].values())
    high = max(references[label].values())
    if bar < low:
        return bar - low
    if bar > high:
        return bar - high
    return 0.0


def score_result(
    label: str,
    *,
    bar: float | None,
    conv: str,
    oracle: int | None,
    wall: float | None,
    references: dict[str, dict[str, float | int]],
) -> dict[str, float | int | str | bool | None]:
    """Score one result against every Baker-24 acceptance criterion."""
    ref = references.get(label)
    if ref is None:
        return {
            "barrier_class": "UNK",
            "barrier_error": None,
            "time_target": None,
            "time_delta": None,
            "time_ok": False,
            "calls_target": None,
            "calls_delta": None,
            "calls_ok": False,
            "accepted": False,
        }

    barriers = {
        label: {
            "cineb": float(ref["barrier_cineb"]),
            "mmf": float(ref["barrier_mmf"]),
        }
    }
    barrier_class = class_ok(label, bar, conv, barriers)
    barrier_error = barrier_interval_error(label, bar, barriers)
    time_target = float(ref["time_target"])
    calls_target = int(ref["calls_target"])
    time_delta = None if wall is None else float(wall) - time_target
    calls_delta = None if oracle is None else int(oracle) - calls_target
    converged = conv == "yes"
    time_ok = converged and wall is not None and float(wall) < time_target
    calls_ok = (
        converged and oracle is not None and int(oracle) < calls_target
    )
    return {
        "barrier_class": barrier_class,
        "barrier_error": barrier_error,
        "time_target": time_target,
        "time_delta": time_delta,
        "time_ok": time_ok,
        "calls_target": calls_target,
        "calls_delta": calls_delta,
        "calls_ok": calls_ok,
        "accepted": barrier_class in ("OK", "LOWER") and time_ok and calls_ok,
    }


CAMPAIGN_CONFIGURATION_FIELDS = (
    "np",
    "device",
    "nimages",
    "metatomic_rotations",
    "metatomic_so3_policy",
    "metatomic_uncertainty",
    "metatomic_deterministic",
    "acquisition",
    "rho_trust",
    "fixed_point_measured_step",
    "fixed_point_reparam",
    "hook_reparam",
    "mmf_perturb",
)

CAMPAIGN_PROVENANCE_FIELDS = (
    "source_sha",
    "algorithm_sha",
    "source_tracked_clean",
    "rgpot_sha",
    "rgpot_tracked_clean",
    "gprn_sha256",
    "gprn_size",
    "runtime_manifest_sha256",
)


def normalize_campaign_argv(argv: list[str]) -> list[str]:
    """Replace cell-specific paths while retaining every algorithm option."""
    if not argv:
        raise ValueError("campaign summary has an empty argv")
    normalized = list(argv)
    path_options = {
        "--reactant": "<reactant>",
        "--product": "<product>",
        "--model": "<model>",
    }
    for option, placeholder in path_options.items():
        try:
            option_index = normalized.index(option)
        except ValueError as error:
            raise ValueError(f"campaign argv is missing {option}") from error
        if option_index + 1 >= len(normalized):
            raise ValueError(f"campaign argv has no value for {option}")
        normalized[option_index + 1] = placeholder
    reactant_index = normalized.index("--reactant")
    if reactant_index == 0:
        raise ValueError("campaign argv has no gprn executable")
    normalized[reactant_index - 1] = "<gprn>"
    if Path(normalized[0]).name == "mpirun":
        normalized[0] = "<mpirun>"
    return normalized


def _artifact_identity(record: dict | None) -> dict | None:
    if record is None:
        return None
    return {
        key: record[key]
        for key in ("sha256", "md5", "size")
        if key in record
    }


def _campaign_configuration(summary: dict) -> dict:
    configuration = {
        field: summary.get(field) for field in CAMPAIGN_CONFIGURATION_FIELDS
    }
    configuration["argv"] = normalize_campaign_argv(summary.get("argv", []))
    return configuration


def _campaign_provenance(summary: dict) -> dict:
    return {field: summary.get(field) for field in CAMPAIGN_PROVENANCE_FIELDS}


def _campaign_input_contract(summary: dict) -> dict:
    contract = summary.get("input_contract") or {}
    artifacts = summary.get("input_artifacts") or {}
    return {
        "manifest": _artifact_identity(contract.get("manifest")),
        "archive": contract.get("archive"),
        "model": _artifact_identity(artifacts.get("model")),
    }


def _require_homogeneous(
    expected: dict, actual: dict, *, kind: str, label: str
) -> None:
    if actual != expected:
        differing = sorted(
            key
            for key in set(expected) | set(actual)
            if expected.get(key) != actual.get(key)
        )
        raise ValueError(
            f"mixed campaign {kind} for {label}: " + ", ".join(differing)
        )


def build_campaign_manifest(
    pass_id: str,
    summaries: list[dict],
    references: dict[str, dict[str, float | int]],
) -> dict:
    """Build a homogeneous, machine-readable campaign provenance record."""
    if not summaries:
        raise ValueError("campaign has no cell summaries")

    configuration = _campaign_configuration(summaries[0])
    provenance = _campaign_provenance(summaries[0])
    input_contract = _campaign_input_contract(summaries[0])
    cells: list[dict] = []
    labels: set[str] = set()

    for summary in summaries:
        label = str(summary.get("label", ""))
        if not label:
            raise ValueError("campaign summary has no label")
        if label in labels:
            raise ValueError(f"duplicate campaign summary: {label}")
        labels.add(label)
        if summary.get("pass_id") != pass_id:
            raise ValueError(
                f"campaign pass mismatch for {label}: {summary.get('pass_id')!r}"
            )
        _require_homogeneous(
            configuration,
            _campaign_configuration(summary),
            kind="configuration",
            label=label,
        )
        _require_homogeneous(
            provenance,
            _campaign_provenance(summary),
            kind="provenance",
            label=label,
        )
        _require_homogeneous(
            input_contract,
            _campaign_input_contract(summary),
            kind="input contract",
            label=label,
        )

        bar = summary.get("bar")
        oracle = summary.get("oracle")
        wall = summary.get("wall")
        score = score_result(
            label,
            bar=float(bar) if bar is not None else None,
            conv=str(summary.get("conv", "?")),
            oracle=int(oracle) if oracle is not None else None,
            wall=float(wall) if wall is not None else None,
            references=references,
        )
        cell = {
            key: summary.get(key)
            for key in (
                "label",
                "conv",
                "bar",
                "oracle",
                "wall",
                "returncode",
                "started_at",
                "finished_at",
            )
        }
        cell["score"] = score
        cell["input_artifacts"] = {
            name: _artifact_identity(record)
            for name, record in (summary.get("input_artifacts") or {}).items()
        }
        if summary.get("_summary_path"):
            cell["source_summary"] = {
                "path": summary["_summary_path"],
                "sha256": summary.get("_summary_sha256"),
            }
        cells.append(cell)

    return {
        "schema_version": 1,
        "pass_id": pass_id,
        "system_count": len(cells),
        "converged_count": sum(cell["conv"] == "yes" for cell in cells),
        "accepted_count": sum(cell["score"]["accepted"] for cell in cells),
        "configuration": configuration,
        "provenance": provenance,
        "input_contract": input_contract,
        "cells": cells,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--launches", type=Path, required=True)
    ap.add_argument("--pass", dest="pass_id", default="pass1")
    ap.add_argument("--baseline", type=Path, default=None)
    ap.add_argument("--marks-baseline", type=Path, default=None)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--json-output", type=Path, default=None)
    args = ap.parse_args()

    references = load_baker_acceptance_references(
        args.baseline, args.marks_baseline
    )
    lines: list[str] = []
    summaries: list[dict] = []
    accepted = 0
    converged = 0
    for label in BAKER_LABELS:
        work = args.launches / f"{args.pass_id}_{label}"
        sj = work / "summary.json"
        if not sj.is_file():
            lines.append(
                f"{label:28s} conv=MISS bar=?            oracle=?    wall=?s np=? device=? class=MISS"
            )
            continue
        s = json.loads(sj.read_text(encoding="utf-8"))
        s["_summary_path"] = str(sj.relative_to(args.launches))
        s["_summary_sha256"] = hashlib.sha256(sj.read_bytes()).hexdigest()
        summaries.append(s)
        bar = s.get("bar")
        orc = s.get("oracle")
        conv = str(s.get("conv", "?"))
        if conv == "yes":
            converged += 1
        bar_value = float(bar) if bar is not None else None
        oracle_value = int(orc) if orc is not None else None
        wall = s.get("wall")
        wall_value = float(wall) if wall is not None else None
        score = score_result(
            label,
            bar=bar_value,
            conv=conv,
            oracle=oracle_value,
            wall=wall_value,
            references=references,
        )
        if score["accepted"]:
            accepted += 1
        ref = references.get(label)
        ref_text = (
            f"{min(float(ref['barrier_cineb']), float(ref['barrier_mmf'])):.6f}"
            f"..{max(float(ref['barrier_cineb']), float(ref['barrier_mmf'])):.6f}"
            if ref is not None
            else "?"
        )
        barrier_error = score["barrier_error"]
        error_text = (
            "?" if barrier_error is None else f"{float(barrier_error):+.6f}"
        )
        time_delta = score["time_delta"]
        calls_delta = score["calls_delta"]
        time_delta_text = (
            "?" if time_delta is None else f"{float(time_delta):+.6f}"
        )
        lines.append(
            f"{label:28s} conv={conv:4s} "
            f"bar={bar if bar is not None else '?':12} "
            f"ref={ref_text:19s} error={error_text:10s} "
            f"oracle={orc if orc is not None else '?'}"
            f"/{score['calls_target'] if score['calls_target'] is not None else '?'} "
            f"calls={'OK' if score['calls_ok'] else 'FAIL'} "
            f"calls_delta={calls_delta if calls_delta is not None else '?'} "
            f"wall={wall if wall is not None else '?'}"
            f"/{score['time_target'] if score['time_target'] is not None else '?'}s "
            f"time={'OK' if score['time_ok'] else 'FAIL'} "
            f"time_delta={time_delta_text} "
        )
        lines[-1] += (
            f"np={s.get('np', '?')} device={s.get('device', '?')} "
            f"class={score['barrier_class']} "
            f"accepted={'yes' if score['accepted'] else 'no'}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.json_output is not None:
        manifest = build_campaign_manifest(args.pass_id, summaries, references)
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(
        f"wrote {args.output} converged={converged}/{len(BAKER_LABELS)} "
        f"accepted={accepted}/{len(BAKER_LABELS)}"
    )
    return 0 if accepted == len(BAKER_LABELS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
