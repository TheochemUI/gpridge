#!/usr/bin/env python3
"""Aggregate fw launch summaries into TERRA_BAKER24*.txt lines."""

from __future__ import annotations

import argparse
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

# Classical true-PES CI-NEB on PET-MAD-S (elja baselines + RunGuide cells).
# Gate: known cells fail when they converge above ref + 0.15 eV; lower saddle
# barriers are retained as a distinct non-failing class.
PETMAD_BAR_REF: dict[str, float] = {
    "01_hcn": 2.16,
    "02_hcch": 0.277,
    "03_h2co": 3.11,
    "04_ch3o": 2.060,
    "05_cyclopropyl": 0.1726,
    "09_parentdielsalder": 0.908,
    "12_ethane_h2_abstraction": 3.16629,
    "15_hocl": 1.506,
    "16_h2po4_anion": 0.279,
    "17_claisen": 1.30,
    "19_hnccs": 0.4525,
    "20_hconh3_cation": 0.339,
    "21_acrolein_rot": 0.333,
    "25_hcnh2": 2.673,
}


def class_ok(label: str, bar: float | None, conv: str) -> str:
    if conv != "yes" or bar is None:
        return "FAIL" if conv != "yes" else "NOBAR"
    ref = PETMAD_BAR_REF.get(label)
    if ref is None:
        return "UNK"
    diff = float(bar) - ref
    if diff < -0.15:
        return "LOWER"
    return "OK" if diff < 0.15 else "WRONG"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--launches", type=Path, required=True)
    ap.add_argument("--pass", dest="pass_id", default="pass1")
    ap.add_argument("-o", "--output", type=Path, required=True)
    args = ap.parse_args()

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
        ck = class_ok(label, float(bar) if bar is not None else None, conv)
        if ck in ("FAIL", "WRONG", "MISS", "NOBAR"):
            class_fail += 1
        lines.append(
            f"{label:28s} conv={conv:4s} "
            f"bar={bar if bar is not None else '?':12} "
            f"oracle={orc if orc is not None else '?':4} "
            f"wall={s.get('wall', '?')}s np={s.get('np', '?')} "
            f"device={s.get('device', '?')} class={ck}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    yes = sum(1 for ln in lines if "conv=yes" in ln)
    print(f"wrote {args.output} yes={yes}/{len(BAKER_LABELS)} class_fail={class_fail}")
    # Full success: all converged AND no known wrong-saddle class fails.
    return 0 if yes == len(BAKER_LABELS) and class_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
