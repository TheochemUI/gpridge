#!/usr/bin/env python3
import argparse
import csv
import pathlib
import re
from typing import Iterable


SYNTHETIC_DEFAULTS = {
    "synthetic_n40": pathlib.Path("bench_data/scalapack_scaling/raw/synth_n40.log"),
    "synthetic_n200": pathlib.Path("bench_data/scalapack_scaling/raw/synth_n200.log"),
}

CUH2_DEFAULT = pathlib.Path("bench_data/scalapack_scaling/raw/cuh2.log")
PETMAD_DEFAULT = pathlib.Path("bench_data/scalapack_scaling/raw/petmad.log")

SYNTHETIC_ROW = re.compile(r"^\s*(\d+)\s+([0-9.]+)\s+([0-9.]+)(?:\s+([0-9.]+))?\s*$")
NP_ROW = re.compile(r"^np=(\d+)\s*$")
WALL_ROW = re.compile(r"^WALL\s+([0-9.]+)s?\s*$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse ScaLAPACK scaling logs into one CSV summary."
    )
    parser.add_argument(
        "--synthetic-log",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Synthetic benchmark log mapping, repeatable.",
    )
    parser.add_argument(
        "--cuh2-log",
        default=str(CUH2_DEFAULT),
        help="Real CuH2 benchmark log.",
    )
    parser.add_argument(
        "--petmad-log",
        default=str(PETMAD_DEFAULT),
        help="Real PET-MAD benchmark log.",
    )
    parser.add_argument(
        "--petmad-ranks",
        default="8,16",
        help="Comma-separated rank order for PET-MAD WALL lines.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output CSV path.",
    )
    return parser.parse_args()


def read_lines(path: pathlib.Path) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def parse_synthetic(
    label: str, path: pathlib.Path
) -> list[dict[str, str | int | float]]:
    rows = []
    for line in read_lines(path):
        match = SYNTHETIC_ROW.match(line)
        if match is None:
            continue
        ranks = int(match.group(1))
        train_ms = float(match.group(2))
        predict_ms = float(match.group(3))
        rows.append(
            {
                "benchmark": label,
                "metric": "train_ms",
                "ranks": ranks,
                "value": train_ms,
                "unit": "ms",
                "source": str(path),
            }
        )
        rows.append(
            {
                "benchmark": label,
                "metric": "predict_ms",
                "ranks": ranks,
                "value": predict_ms,
                "unit": "ms",
                "source": str(path),
            }
        )
        variance_ms = match.group(4)
        if variance_ms is not None:
            rows.append(
                {
                    "benchmark": label,
                    "metric": "variance_ms",
                    "ranks": ranks,
                    "value": float(variance_ms),
                    "unit": "ms",
                    "source": str(path),
                }
            )
    return rows


def parse_np_wall(
    benchmark: str, path: pathlib.Path
) -> list[dict[str, str | int | float]]:
    rows = []
    pending_rank = None
    for line in read_lines(path):
        np_match = NP_ROW.match(line)
        if np_match is not None:
            pending_rank = int(np_match.group(1))
            continue
        wall_match = WALL_ROW.match(line)
        if wall_match is None or pending_rank is None:
            continue
        rows.append(
            {
                "benchmark": benchmark,
                "metric": "wall_s",
                "ranks": pending_rank,
                "value": float(wall_match.group(1)),
                "unit": "s",
                "source": str(path),
            }
        )
        pending_rank = None
    return rows


def parse_petmad(
    path: pathlib.Path, ranks: Iterable[int]
) -> list[dict[str, str | int | float]]:
    tagged_rows = parse_np_wall("petmad", path)
    if tagged_rows:
        return tagged_rows

    wall_values = []
    for line in read_lines(path):
        wall_match = WALL_ROW.match(line)
        if wall_match is not None:
            wall_values.append(float(wall_match.group(1)))

    rows = []
    for rank, wall_s in zip(ranks, wall_values):
        rows.append(
            {
                "benchmark": "petmad",
                "metric": "wall_s",
                "ranks": rank,
                "value": wall_s,
                "unit": "s",
                "source": str(path),
            }
        )
    return rows


def main() -> int:
    args = parse_args()
    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    synthetic_logs = dict(SYNTHETIC_DEFAULTS)
    for item in args.synthetic_log:
        label, raw_path = item.split("=", 1)
        synthetic_logs[label] = pathlib.Path(raw_path)

    rows = []
    for label, path in synthetic_logs.items():
        rows.extend(parse_synthetic(label, path))

    rows.extend(parse_np_wall("cuh2", pathlib.Path(args.cuh2_log)))
    petmad_ranks = [int(raw) for raw in args.petmad_ranks.split(",") if raw]
    rows.extend(parse_petmad(pathlib.Path(args.petmad_log), petmad_ranks))

    rows.sort(
        key=lambda row: (str(row["benchmark"]), str(row["metric"]), int(row["ranks"]))
    )

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["benchmark", "metric", "ranks", "value", "unit", "source"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
