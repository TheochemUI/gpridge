#!/usr/bin/env python3
"""Aggregate fw launch summaries into TERRA_BAKER24*.txt lines."""

from __future__ import annotations

import argparse
import csv
import json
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


def class_ok(
    label: str,
    bar: float | None,
    conv: str,
    references: dict[str, dict[str, float]] | None = None,
) -> str:
    if conv != "yes" or bar is None:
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
    if bar is None or label not in references:
        return None
    low = min(references[label].values())
    high = max(references[label].values())
    if bar < low:
        return bar - low
    if bar > high:
        return bar - high
    return 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--launches", type=Path, required=True)
    ap.add_argument("--pass", dest="pass_id", default="pass1")
    ap.add_argument("--baseline", type=Path, default=None)
    ap.add_argument("-o", "--output", type=Path, required=True)
    args = ap.parse_args()

    references = load_petmad_barrier_references(args.baseline)
    lines: list[str] = []
    class_fail = 0
    for label in BAKER_LABELS:
        work = args.launches / f"{args.pass_id}_{label}"
        sj = work / "summary.json"
        if not sj.is_file():
            lines.append(
                f"{label:28s} conv=MISS bar=?            oracle=?    wall=?s np=? device=? class=MISS"
            )
            class_fail += 1
            continue
        s = json.loads(sj.read_text(encoding="utf-8"))
        bar = s.get("bar")
        orc = s.get("oracle")
        conv = str(s.get("conv", "?"))
        bar_value = float(bar) if bar is not None else None
        ck = class_ok(label, bar_value, conv, references)
        if ck != "OK":
            class_fail += 1
        ref = references.get(label)
        ref_text = (
            f"{min(ref.values()):.6f}..{max(ref.values()):.6f}"
            if ref is not None
            else "?"
        )
        interval_error = barrier_interval_error(label, bar_value, references)
        error_text = "?" if interval_error is None else f"{interval_error:+.6f}"
        lines.append(
            f"{label:28s} conv={conv:4s} "
            f"bar={bar if bar is not None else '?':12} "
            f"ref={ref_text:19s} error={error_text:10s} "
            f"oracle={orc if orc is not None else '?':4} "
            f"wall={s.get('wall', '?')}s np={s.get('np', '?')} "
            f"device={s.get('device', '?')} class={ck}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    converged = sum(1 for ln in lines if "conv=yes" in ln)
    accepted = len(BAKER_LABELS) - class_fail
    print(
        f"wrote {args.output} converged={converged}/{len(BAKER_LABELS)} "
        f"accepted={accepted}/{len(BAKER_LABELS)}"
    )
    return 0 if accepted == len(BAKER_LABELS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
