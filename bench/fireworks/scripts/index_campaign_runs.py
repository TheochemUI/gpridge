#!/usr/bin/env python3
"""Build a deterministic provenance ledger for Baker campaign attempts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ARTIFACT_NAMES = ("summary.json", "summary.txt", "run.log")


def _artifact_identity(path: Path, root: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "path": str(path.relative_to(root)),
        "sha256": digest.hexdigest(),
        "size": path.stat().st_size,
    }


def build_run_ledger(launches: Path, *, prefix: str = "b24") -> dict:
    """Index every matching launch directory, including incomplete attempts."""
    runs = []
    for work in sorted(
        path
        for path in launches.iterdir()
        if path.is_dir() and path.name.startswith(prefix)
    ):
        artifacts = {
            name: _artifact_identity(work / name, launches)
            for name in ARTIFACT_NAMES
            if (work / name).is_file()
        }
        record = {
            "run_id": work.name,
            "state": "recorded" if "summary.json" in artifacts else "incomplete",
            "artifacts": artifacts,
        }
        if "summary.json" in artifacts:
            summary = json.loads((work / "summary.json").read_text(encoding="utf-8"))
            if not isinstance(summary, dict):
                raise ValueError(f"{work.name}/summary.json is not a JSON object")
            record["summary"] = summary
        runs.append(record)

    completed_records = sum(run["state"] == "recorded" for run in runs)
    return {
        "schema_version": 1,
        "prefix": prefix,
        "counts": {
            "attempts": len(runs),
            "completed_records": completed_records,
            "incomplete_attempts": len(runs) - completed_records,
        },
        "runs": runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", default="b24")
    args = parser.parse_args()

    ledger = build_run_ledger(args.launches, prefix=args.prefix)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(ledger, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
