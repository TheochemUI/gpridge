#!/usr/bin/env python3
"""Aggregate fw launch summaries into TERRA_BAKER24*.txt lines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from baker_firetasks import BAKER_LABELS


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--launches", type=Path, required=True)
    ap.add_argument("--pass", dest="pass_id", default="pass1")
    ap.add_argument("-o", "--output", type=Path, required=True)
    args = ap.parse_args()

    lines: list[str] = []
    for label in BAKER_LABELS:
        work = args.launches / f"{args.pass_id}_{label}"
        sj = work / "summary.json"
        if not sj.is_file():
            lines.append(
                f"{label:28s} conv=MISS bar=?            oracle=?    wall=?s np=? device=?"
            )
            continue
        s = json.loads(sj.read_text(encoding="utf-8"))
        bar = s.get("bar")
        orc = s.get("oracle")
        lines.append(
            f"{label:28s} conv={str(s.get('conv', '?')):4s} "
            f"bar={bar if bar is not None else '?':12} "
            f"oracle={orc if orc is not None else '?':4} "
            f"wall={s.get('wall', '?')}s np={s.get('np', '?')} "
            f"device={s.get('device', '?')}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    yes = sum(1 for ln in lines if "conv=yes" in ln)
    print(f"wrote {args.output} yes={yes}/{len(BAKER_LABELS)}")
    return 0 if yes == len(BAKER_LABELS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
