#!/usr/bin/env python3
"""Reproduce and analyse a completed secant v3.1 campaign."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from campaign_v31 import (
    COUNTERS,
    SESSION_FIELDS,
    BandEnergy,
    band_energy,
    parse_log,
    sha256,
)


RESULT_EXTRA = (
    "baseline_calls delta_calls same_saddle rmsd energy_delta"
).split()
PER_SYSTEM_FIELDS = (
    "host_id revision system arm method calls_a calls_a2 calls_b "
    "delta_b_minus_a certified_a certified_a2 certified_b wall_a_s wall_a2_s "
    "wall_b_s gross_calls_saved net_calls_saved probe_calls "
    "seed_calls_identical seed_band_identical abba_calls_identical "
    "abba_band_identical rss_anon_peak_kb ru_maxrss_peak_kb vmhwm_peak_kb "
    "null_band_energy_count replacements inconclusive"
).split()
SUMMARY_FIELDS = (
    "host_id revision arm method systems calls_a calls_b "
    "per_cell_deltas certified_a certified_b median_delta iqr_delta "
    "gross_calls_saved net_calls_saved probe_calls wall_a_median_s "
    "wall_b_median_s rss_anon_peak_kb ru_maxrss_peak_kb vmhwm_peak_kb "
    "seed_calls_identical seed_band_identical null_band_energy_count "
    "null_band_energy_cells mwu_p_less median_verdict gross_verdict "
    "net_verdict"
).split()
AA_FIELDS = (
    "host_id revision system calls_a calls_a2 delta_a2_minus_a "
    "certified_a certified_a2 wall_a_s wall_a2_s calls_identical "
    "band_hashes_identical"
).split()
REPARSED_FIELDS = (
    *COUNTERS,
    "true_force_calls",
    "neb_calls",
    "dimer_calls",
    "prfo_calls",
    "certificate_calls",
    "index_calls",
    "validation_calls",
    "converged",
    "certified",
    "stop_reason",
    "final_max_true_force",
    "saddle_index",
    "lowest_curvature",
    "timeout",
    "endpoint_connectivity",
    "forward_bonds",
    "reverse_bonds",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_journal(path: Path) -> list[dict[str, str]]:
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"journal line {number}: {error}") from error
        if set(row) != set(SESSION_FIELDS):
            raise ValueError(f"journal line {number}: fields differ")
        rows.append(row)
    return rows


def write_csv(path: Path, fields: list[str] | tuple[str, ...], rows) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def sanitize(text: str) -> str:
    text = re.sub(
        r"(?<!\w)/(?:[^\s:;,]+/)+[^\s:;,]*",
        "<path>",
        text,
    )
    return text.replace("\r", "")


def certified(row: dict[str, str]) -> bool:
    if row.get("timeout") == "1":
        return False
    return row["stop_reason"] == "certified"


def inconclusive(row: dict[str, str]) -> bool:
    if row.get("timeout") == "1":
        return True
    return row["stop_reason"] in {
        "wall-limit",
        "nonzero-exit",
        "memory_probe_missing",
        "secant_path_not_run",
    }


def call_delta(baseline: float, candidate: float) -> float:
    """Candidate calls minus baseline calls.

    A miss is ranked at positive infinity. Two misses are a tie, so
    the delta is zero instead of the indeterminate infinity gap.
    """
    if math.isinf(baseline) and math.isinf(candidate):
        return 0.0
    return candidate - baseline


def ranked_call(calls: str, certified_flag: str) -> float:
    """Protocol rank: an uncertified side, or a blank call string, is +inf."""
    if certified_flag == "1" and calls:
        return float(calls)
    return math.inf


def protocol_delta(
    baseline_calls: str,
    baseline_certified: str,
    candidate_calls: str,
    candidate_certified: str,
) -> float:
    return call_delta(
        ranked_call(baseline_calls, baseline_certified),
        ranked_call(candidate_calls, candidate_certified),
    )


def format_delta(value: float) -> str:
    """Render a protocol delta. Two misses are 0; a one-sided miss is ±inf."""
    if math.isnan(value):
        return ""
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if value == math.trunc(value):
        return str(int(value))
    return f"{value:.6g}"


# Statuses written by the campaign after parse_log. Reparse must apply
# the same overlay or a journal row will not reproduce.
RECORDED_STATUSES = {
    "null_band_energy",
    "missing_band_energy",
    "memory_probe_missing",
    "secant_path_not_run",
    "timeout",
}


def apply_recorded_status(parsed: dict[str, str], status: str) -> None:
    """Copy a campaign status onto stop_reason when parse_log does not emit it."""
    if status in RECORDED_STATUSES:
        parsed["stop_reason"] = status


def energy_reproduces(band: BandEnergy, source: dict[str, str]) -> bool:
    """True when the band text matches the journal.

    A timeout is labeled from the log before the band is read. The
    journal keeps that status and stores the band text, which is empty
    when the band is missing or its energy is JSON null. Those band
    labels are not the journal status. The empty texts still match.
    """
    if band.value != source["energy"]:
        return False
    if band.status in {"ok", source["status"]}:
        return True
    return (
        source["status"] == "timeout"
        and source["energy"] == ""
        and band.status in {"null_band_energy", "missing_band_energy"}
    )


def partial_snapshot(campaign: Path, partial_flag: bool) -> bool:
    marker = campaign / "PARTIAL.json"
    if marker.is_file():
        try:
            payload = json.loads(marker.read_text())
        except json.JSONDecodeError as error:
            raise ValueError(f"PARTIAL.json: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError("PARTIAL.json: expected an object")
        if payload.get("status") == "partial":
            return True
    return partial_flag


def saddle_image(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    lines = path.read_text(errors="replace").splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("Generated by")]
    frames = [lines[a:b] for a, b in zip(starts, [*starts[1:], len(lines)])]
    if not frames:
        return None
    try:
        best = max(frames, key=lambda frame: float(json.loads(frame[1])["energy"]))
        ntypes = int(best[6].split()[0])
        counts = [int(item) for item in best[7].split()[:ntypes]]
        positions = []
        line = 9
        for count in counts:
            line += 2
            for _ in range(count):
                positions.append([float(item) for item in best[line].split()[:3]])
                line += 1
        return np.asarray(positions)
    except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean(0)
    b = b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    sign = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag([1.0, 1.0, sign]) @ vt
    return float(np.sqrt(((a @ rotation - b) ** 2).sum() / len(a)))


def unique(rows: list[dict[str, str]], field: str) -> list[str]:
    return sorted({row[field] for row in rows})


def one_value(rows: list[dict[str, str]], field: str) -> str:
    values = unique(rows, field)
    return values[0] if len(values) == 1 else ""


def median(values: list[float]) -> float:
    """Median. Opposite infinities in the two central places are undefined."""
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        raise statistics.StatisticsError("median requires at least one value")
    if count % 2 == 1:
        return float(ordered[count // 2])
    left = ordered[count // 2 - 1]
    right = ordered[count // 2]
    if (
        math.isinf(left)
        and math.isinf(right)
        and math.copysign(1.0, left) != math.copysign(1.0, right)
    ):
        return math.nan
    return float(statistics.median(ordered))


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return float(ordered[low])
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def number(value: float) -> str:
    if math.isinf(value):
        return "inf"
    if math.isnan(value):
        return ""
    return f"{value:.6g}"


def rank_values(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2.0
        for index in order[start:end]:
            ranks[index] = rank
        start = end
    return ranks


def mwu_less(candidate: list[float], baseline: list[float]) -> float:
    n = len(candidate)
    combined = [*candidate, *baseline]
    ranks = rank_values(combined)
    observed = sum(ranks[:n]) - n * (n + 1) / 2
    total = 0
    no_larger = 0
    for selected in itertools.combinations(range(2 * n), n):
        u = sum(ranks[index] for index in selected) - n * (n + 1) / 2
        total += 1
        no_larger += int(u <= observed + 1e-12)
    return no_larger / total


def verdict(
    *,
    candidate_certified: int,
    baseline_certified: int,
    value: float,
    has_inconclusive: bool,
) -> str:
    if has_inconclusive or math.isnan(value):
        return "INCONCLUSIVE"
    if candidate_certified >= baseline_certified and value < 0:
        return "WIN"
    if candidate_certified == baseline_certified and value == 0:
        return "NO-CHANGE"
    return "LOSS"


def savings_verdict(
    *,
    candidate_certified: int,
    baseline_certified: int,
    saved: int,
    has_inconclusive: bool,
) -> str:
    if has_inconclusive:
        return "INCONCLUSIVE"
    if candidate_certified >= baseline_certified and saved > 0:
        return "WIN"
    if candidate_certified == baseline_certified and saved == 0:
        return "NO-CHANGE"
    return "LOSS"


def markdown_table(columns: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new path")
    try:
        sessions = read_journal(args.campaign / "journal.jsonl")
    except ValueError as error:
        parser.error(str(error))
    if not args.partial and len(sessions) != 1440:
        parser.error(f"campaign has {len(sessions)} sessions, expected 1440")
    if len({row["run_id"] for row in sessions}) != len(sessions):
        parser.error("campaign has duplicate run identifiers")

    raw_rows = []
    geometry: dict[str, np.ndarray | None] = {}
    for source in sessions:
        run_dir = args.campaign / "runs" / source["run_id"]
        stdout = (run_dir / "stdout.log").read_text(errors="replace")
        got = parse_log(stdout, int(source["exit_code"]))
        band = band_energy(run_dir / "band.con")
        apply_recorded_status(got, source["status"])
        for field in REPARSED_FIELDS:
            if got[field] != source[field]:
                parser.error(
                    f"{source['run_id']}: {field} journal={source[field]!r} "
                    f"log={got[field]!r}"
                )
        if not energy_reproduces(band, source):
            parser.error(f"{source['run_id']}: energy does not reproduce")
        if sha256(run_dir / "band.con") != source["band_sha256"]:
            parser.error(f"{source['run_id']}: band hash does not reproduce")
        row = dict(source)
        output_path = args.campaign / row["raw_solver_output"]
        if sha256(output_path) != row["raw_solver_output_sha256"]:
            parser.error(f"{source['run_id']}: solver output does not reproduce")
        row["stderr_tail"] = sanitize(row["stderr_tail"])
        raw_rows.append(row)
        geometry[row["run_id"]] = saddle_image(run_dir / "band.con")

    blocks: dict[int, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in raw_rows:
        blocks[int(row["block_order"])][row["block_position"]] = row
    complete_positions = {"A", "B1", "B2", "A2"}
    if not args.partial and any(
        set(block) != complete_positions for block in blocks.values()
    ):
        parser.error("one or more ABBA blocks are incomplete")
    complete_blocks = {
        number for number, block in blocks.items()
        if set(block) == complete_positions
    }
    analysis_rows = [
        row for row in raw_rows
        if int(row["block_order"]) in complete_blocks
    ]

    result_rows = []
    for row in raw_rows:
        block = blocks[int(row["block_order"])]
        baseline = block["A"]
        if row["block_position"].startswith("B"):
            comparison = baseline
        elif row["block_position"] == "A2":
            comparison = baseline
        else:
            comparison = row
        if row["true_force_calls"] and comparison["true_force_calls"]:
            delta = str(
                int(row["true_force_calls"])
                - int(comparison["true_force_calls"])
            )
        else:
            delta = ""
        first = geometry[row["run_id"]]
        second = geometry[comparison["run_id"]]
        rmsd = ""
        if first is not None and second is not None and first.shape == second.shape:
            rmsd = number(kabsch_rmsd(first, second))
        try:
            energy_delta = number(
                float(row["energy"]) - float(comparison["energy"])
            )
        except ValueError:
            energy_delta = ""
        bonds_known = all(
            item
            for item in (
                row["forward_bonds"],
                row["reverse_bonds"],
                comparison["forward_bonds"],
                comparison["reverse_bonds"],
            )
        )
        if certified(row) and certified(comparison) and bonds_known:
            same = (
                "YES"
                if {row["forward_bonds"], row["reverse_bonds"]}
                == {
                    comparison["forward_bonds"],
                    comparison["reverse_bonds"],
                }
                else "NO"
            )
        elif row is comparison:
            same = "SELF"
        else:
            same = "UNRESOLVED"
        result_rows.append(
            {
                **row,
                "baseline_calls": comparison["true_force_calls"],
                "delta_calls": delta,
                "same_saddle": same,
                "rmsd": rmsd,
                "energy_delta": energy_delta,
            }
        )
    for raw, result in zip(raw_rows, result_rows):
        for field in SESSION_FIELDS:
            if raw[field] != result[field]:
                parser.error(
                    f"{raw['run_id']}: raw/results disagree on {field}"
                )

    grouped: dict[
        tuple[str, str, str],
        list[dict[str, str]],
    ] = defaultdict(list)
    for row in analysis_rows:
        grouped[
            (row["system"], row["comparison_arm"], row["method"])
        ].append(row)
    per_system = []
    for (system, arm, method), rows in sorted(grouped.items()):
        by_position = {
            position: [
                row for row in rows if row["block_position"] == position
            ]
            for position in ("A", "B1", "B2", "A2")
        }
        a_rows = by_position["A"]
        a2_rows = by_position["A2"]
        b_rows = [*by_position["B1"], *by_position["B2"]]
        calls_a = one_value(a_rows, "true_force_calls")
        calls_a2 = one_value(a2_rows, "true_force_calls")
        calls_b = one_value(b_rows, "true_force_calls")
        hashes_a = unique(a_rows, "band_sha256")
        hashes_a2 = unique(a2_rows, "band_sha256")
        hashes_b = unique(b_rows, "band_sha256")
        seed_calls_identical = bool(calls_a and calls_a2 and calls_b)
        seed_band_identical = (
            len(hashes_a) == len(hashes_a2) == len(hashes_b) == 1
            and all(hashes_a + hashes_a2 + hashes_b)
        )
        abba_calls_identical = calls_a == calls_a2 and bool(calls_a)
        abba_band_identical = hashes_a == hashes_a2 and len(hashes_a) == 1
        cert_a = all(certified(row) for row in a_rows)
        cert_a2 = all(certified(row) for row in a2_rows)
        cert_b = all(certified(row) for row in b_rows)
        null_count = sum(
            row["status"] == "null_band_energy" for row in b_rows
        )
        replacements = null_count
        has_inconclusive = (
            any(inconclusive(row) for row in rows)
            or replacements > 2
        )
        delta = format_delta(
            protocol_delta(
                calls_a,
                "1" if cert_a else "0",
                calls_b,
                "1" if cert_b else "0",
            )
        )
        probes = (
            int(one_value(b_rows, "secant_hvp_calls") or 0)
            if seed_calls_identical
            else 0
        )
        net_saved = (
            int(calls_a) - int(calls_b)
            if calls_a and calls_b
            else 0
        )
        gross_saved = net_saved + probes
        per_system.append(
            {
                "host_id": rows[0]["host_id"],
                "revision": b_rows[0]["revision"],
                "system": system,
                "arm": arm,
                "method": method,
                "calls_a": calls_a,
                "calls_a2": calls_a2,
                "calls_b": calls_b,
                "delta_b_minus_a": delta,
                "certified_a": "1" if cert_a else "0",
                "certified_a2": "1" if cert_a2 else "0",
                "certified_b": "1" if cert_b else "0",
                "wall_a_s": number(median([float(row["wall_s"]) for row in a_rows])),
                "wall_a2_s": number(
                    median([float(row["wall_s"]) for row in a2_rows])
                ),
                "wall_b_s": number(median([float(row["wall_s"]) for row in b_rows])),
                "gross_calls_saved": str(gross_saved),
                "net_calls_saved": str(net_saved),
                "probe_calls": str(probes),
                "seed_calls_identical": "yes" if seed_calls_identical else "no",
                "seed_band_identical": "yes" if seed_band_identical else "no",
                "abba_calls_identical": "yes" if abba_calls_identical else "no",
                "abba_band_identical": "yes" if abba_band_identical else "no",
                "rss_anon_peak_kb": str(
                    max(int(row["rss_anon_peak_kb"]) for row in b_rows)
                ),
                "ru_maxrss_peak_kb": str(
                    max(int(row["ru_maxrss_kb"]) for row in b_rows)
                ),
                "vmhwm_peak_kb": str(
                    max(int(row["vmhwm_peak_kb"]) for row in b_rows)
                ),
                "null_band_energy_count": str(null_count),
                "replacements": str(replacements),
                "inconclusive": "yes" if has_inconclusive else "no",
            }
        )

    aa_band = []
    for system in sorted({row["system"] for row in analysis_rows}):
        system_rows = [row for row in analysis_rows if row["system"] == system]
        a_rows = [row for row in system_rows if row["block_position"] == "A"]
        a2_rows = [row for row in system_rows if row["block_position"] == "A2"]
        calls_a = one_value(a_rows, "true_force_calls")
        calls_a2 = one_value(a2_rows, "true_force_calls")
        hashes_a = unique(a_rows, "band_sha256")
        hashes_a2 = unique(a2_rows, "band_sha256")
        aa_band.append(
            {
                "host_id": system_rows[0]["host_id"],
                "revision": system_rows[0]["revision"],
                "system": system,
                "calls_a": calls_a,
                "calls_a2": calls_a2,
                "delta_a2_minus_a": (
                    str(int(calls_a2) - int(calls_a))
                    if calls_a and calls_a2
                    else ""
                ),
                "certified_a": (
                    "1" if all(certified(row) for row in a_rows) else "0"
                ),
                "certified_a2": (
                    "1" if all(certified(row) for row in a2_rows) else "0"
                ),
                "wall_a_s": number(
                    median([float(row["wall_s"]) for row in a_rows])
                ),
                "wall_a2_s": number(
                    median([float(row["wall_s"]) for row in a2_rows])
                ),
                "calls_identical": (
                    "yes" if calls_a and calls_a == calls_a2 else "no"
                ),
                "band_hashes_identical": (
                    "yes"
                    if len(hashes_a) == 1 and hashes_a == hashes_a2
                    else "no"
                ),
            }
        )

    by_arm: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in per_system:
        by_arm[(row["arm"], row["method"])].append(row)
    summaries = []
    for (arm, method), rows in sorted(by_arm.items()):
        candidate = []
        baseline = []
        deltas = []
        for row in rows:
            baseline.append(ranked_call(row["calls_a"], row["certified_a"]))
            candidate.append(ranked_call(row["calls_b"], row["certified_b"]))
            deltas.append(
                protocol_delta(
                    row["calls_a"],
                    row["certified_a"],
                    row["calls_b"],
                    row["certified_b"],
                )
            )
        candidate_certified = sum(int(row["certified_b"]) for row in rows)
        baseline_certified = sum(int(row["certified_a"]) for row in rows)
        has_inconclusive = any(row["inconclusive"] == "yes" for row in rows)
        median_delta = median(deltas)
        gross_saved = sum(int(row["gross_calls_saved"]) for row in rows)
        net_saved = sum(int(row["net_calls_saved"]) for row in rows)
        probes = sum(int(row["probe_calls"]) for row in rows)
        null_rows = sum(int(row["null_band_energy_count"]) for row in rows)
        null_cells = [
            row["system"]
            for row in rows
            if int(row["null_band_energy_count"]) > 0
        ]
        summaries.append(
            {
                "host_id": rows[0]["host_id"],
                "revision": rows[0]["revision"],
                "arm": arm,
                "method": method,
                "systems": str(len(rows)),
                "calls_a": ";".join(row["calls_a"] or "NA" for row in rows),
                "calls_b": ";".join(row["calls_b"] or "NA" for row in rows),
                "per_cell_deltas": ";".join(
                    row["delta_b_minus_a"] for row in rows
                ),
                "certified_a": str(baseline_certified),
                "certified_b": str(candidate_certified),
                "median_delta": number(median_delta),
                "iqr_delta": number(
                    percentile(deltas, 0.75) - percentile(deltas, 0.25)
                ),
                "gross_calls_saved": str(gross_saved),
                "net_calls_saved": str(net_saved),
                "probe_calls": str(probes),
                "wall_a_median_s": number(
                    median([float(row["wall_a_s"]) for row in rows])
                ),
                "wall_b_median_s": number(
                    median([float(row["wall_b_s"]) for row in rows])
                ),
                "rss_anon_peak_kb": str(
                    max(int(row["rss_anon_peak_kb"]) for row in rows)
                ),
                "ru_maxrss_peak_kb": str(
                    max(int(row["ru_maxrss_peak_kb"]) for row in rows)
                ),
                "vmhwm_peak_kb": str(
                    max(int(row["vmhwm_peak_kb"]) for row in rows)
                ),
                "seed_calls_identical": (
                    "yes"
                    if all(row["seed_calls_identical"] == "yes" for row in rows)
                    else "no"
                ),
                "seed_band_identical": (
                    "yes"
                    if all(row["seed_band_identical"] == "yes" for row in rows)
                    else "no"
                ),
                "null_band_energy_count": str(null_rows),
                "null_band_energy_cells": ";".join(null_cells),
                "mwu_p_less": number(mwu_less(candidate, baseline)),
                "median_verdict": verdict(
                    candidate_certified=candidate_certified,
                    baseline_certified=baseline_certified,
                    value=median_delta,
                    has_inconclusive=has_inconclusive,
                ),
                "gross_verdict": savings_verdict(
                    candidate_certified=candidate_certified,
                    baseline_certified=baseline_certified,
                    saved=gross_saved,
                    has_inconclusive=has_inconclusive,
                ),
                "net_verdict": savings_verdict(
                    candidate_certified=candidate_certified,
                    baseline_certified=baseline_certified,
                    saved=net_saved,
                    has_inconclusive=has_inconclusive,
                ),
            }
        )

    args.out.mkdir(parents=True)
    write_csv(args.out / "sessions.csv", SESSION_FIELDS, raw_rows)
    write_csv(
        args.out / "results.csv",
        [*SESSION_FIELDS, *RESULT_EXTRA],
        result_rows,
    )
    write_csv(args.out / "per_system.csv", PER_SYSTEM_FIELDS, per_system)
    write_csv(args.out / "summary.csv", SUMMARY_FIELDS, summaries)
    write_csv(args.out / "aa_band.csv", AA_FIELDS, aa_band)

    revisions = sorted({(row["build"], row["revision"]) for row in raw_rows})
    machine = raw_rows[0]["host_id"]
    try:
        partial = partial_snapshot(args.campaign, args.partial)
    except ValueError as error:
        parser.error(str(error))
    if partial:
        document = ["# Secant v3.1 partial results"]
    else:
        document = ["# Secant v3.1 full-panel results"]
    document += markdown_table(
        ["host_id", "Build", "Revision"],
        [[machine, build, revision] for build, revision in revisions],
    )
    document += ["", "## Arm verdicts"]
    document += markdown_table(
        [
            "Arm",
            "Calls A",
            "Calls B",
            "Ranked cell deltas",
            "Certified",
            "Median",
            "Gross saved",
            "Net saved",
            "Probes",
            "Seeds calls",
            "Seeds bands",
            "Null energy",
            "Null cells",
            "MWU p",
            "Median verdict",
            "Gross verdict",
            "Net verdict",
        ],
        [
            [
                row["arm"] if row["method"] == "none"
                else f"{row['arm']}/{row['method']}",
                row["calls_a"],
                row["calls_b"],
                row["per_cell_deltas"],
                f"{row['certified_b']}/{row['certified_a']}",
                row["median_delta"],
                row["gross_calls_saved"],
                row["net_calls_saved"],
                row["probe_calls"],
                row["seed_calls_identical"],
                row["seed_band_identical"],
                row["null_band_energy_count"],
                row["null_band_energy_cells"],
                row["mwu_p_less"],
                row["median_verdict"],
                row["gross_verdict"],
                row["net_verdict"],
            ]
            for row in summaries
        ],
    )
    document += ["", "## A/A band"]
    document += markdown_table(
        [
            "System",
            "A",
            "A2",
            "Delta",
            "Certified A/A2",
            "Wall A/A2 s",
            "Calls identical",
            "Bands identical",
        ],
        [
            [
                row["system"],
                row["calls_a"] or "NA",
                row["calls_a2"] or "NA",
                row["delta_a2_minus_a"] or "inf",
                f"{row['certified_a']}/{row['certified_a2']}",
                f"{row['wall_a_s']}/{row['wall_a2_s']}",
                row["calls_identical"],
                row["band_hashes_identical"],
            ]
            for row in aa_band
        ],
    )
    document += [
        "",
        "Ranked delta is the protocol delta: an uncertified side is +inf, "
        "two misses are 0, and two certified cells keep the finite gap.",
        "",
        "## Per-system arms",
    ]
    document += markdown_table(
        [
            "System",
            "Arm",
            "A",
            "A2",
            "B",
            "Ranked delta",
            "Certified A/A2/B",
            "Wall A/A2/B s",
            "Gross",
            "Net",
            "Probes",
            "Seed calls",
            "Seed bands",
            "Null energy",
            "Replacements",
            "RssAnon KiB",
        ],
        [
            [
                row["system"],
                row["arm"] if row["method"] == "none"
                else f"{row['arm']}/{row['method']}",
                row["calls_a"] or "NA",
                row["calls_a2"] or "NA",
                row["calls_b"] or "NA",
                row["delta_b_minus_a"],
                (
                    f"{row['certified_a']}/{row['certified_a2']}/"
                    f"{row['certified_b']}"
                ),
                f"{row['wall_a_s']}/{row['wall_a2_s']}/{row['wall_b_s']}",
                row["gross_calls_saved"],
                row["net_calls_saved"],
                row["probe_calls"],
                row["seed_calls_identical"],
                row["seed_band_identical"],
                row["null_band_energy_count"],
                row["replacements"],
                row["rss_anon_peak_kb"],
            ]
            for row in per_system
        ],
    )
    (args.out / "results.md").write_text("\n".join(document) + "\n")

    reread_raw = read_csv(args.out / "sessions.csv")
    reread_results = read_csv(args.out / "results.csv")
    if len(reread_raw) != len(reread_results):
        parser.error("sessions/results row counts differ after writing")
    for raw, result in zip(reread_raw, reread_results):
        for field in SESSION_FIELDS:
            if raw[field] != result[field]:
                parser.error(
                    f"{raw['run_id']}: persisted sessions/results disagree on {field}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
