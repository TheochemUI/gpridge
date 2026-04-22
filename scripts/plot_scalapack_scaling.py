#!/usr/bin/env python3
import argparse
import csv
import math
import pathlib
from collections import defaultdict

import matplotlib.pyplot as plt


TITLE_MAP = {
    ("synthetic_n40", "train_ms"): "Synthetic train (n_obs=40)",
    ("synthetic_n40", "predict_ms"): "Synthetic predict (n_obs=40)",
    ("synthetic_n40", "variance_ms"): "Synthetic variance (n_obs=40)",
    ("synthetic_n200", "train_ms"): "Synthetic train (n_obs=200)",
    ("synthetic_n200", "predict_ms"): "Synthetic predict (n_obs=200)",
    ("synthetic_n200", "variance_ms"): "Synthetic variance (n_obs=200)",
    ("cuh2", "wall_s"): "Real CuH2 wall time",
    ("petmad", "wall_s"): "Real PET-MAD wall time",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot ScaLAPACK scaling figures from parsed CSV data."
    )
    parser.add_argument("--input", required=True, help="Input CSV path.")
    parser.add_argument("--output-dir", required=True, help="Output directory.")
    return parser.parse_args()


def load_rows(path: pathlib.Path) -> dict[tuple[str, str], list[tuple[int, float]]]:
    groups = defaultdict(list)
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["benchmark"], row["metric"])
            groups[key].append((int(row["ranks"]), float(row["value"])))

    for values in groups.values():
        values.sort()
    return groups


def main() -> int:
    args = parse_args()
    input_path = pathlib.Path(args.input)
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    groups = load_rows(input_path)
    if not groups:
        raise SystemExit(f"No rows found in {input_path}")

    ordered_keys = [key for key in TITLE_MAP if key in groups]
    if not ordered_keys:
        ordered_keys = sorted(groups)

    nplots = len(ordered_keys)
    ncols = 2 if nplots > 1 else 1
    nrows = math.ceil(nplots / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.5 * nrows))
    if hasattr(axes, "flat"):
        axes = list(axes.flat)
    else:
        axes = [axes]

    for ax, key in zip(axes, ordered_keys):
        values = groups[key]
        ranks = [rank for rank, _ in values]
        wall = [value for _, value in values]
        baseline = wall[0]
        speedup = [baseline / value for value in wall]
        ideal = [rank / ranks[0] for rank in ranks]

        ax.plot(ranks, ideal, linestyle="--", color="#8f8f8f", label="ideal")
        ax.plot(ranks, speedup, marker="o", color="#005f73", label="measured")
        ax.set_title(TITLE_MAP.get(key, f"{key[0]} {key[1]}"))
        ax.set_xlabel("MPI ranks")
        ax.set_ylabel("Speedup")
        ax.set_xticks(ranks)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")

    for ax in axes[nplots:]:
        ax.axis("off")

    fig.suptitle("ScaLAPACK Strong Scaling", fontsize=16)
    fig.tight_layout()
    png_path = output_dir / "scalapack_strong_scaling.png"
    pdf_path = output_dir / "scalapack_strong_scaling.pdf"
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
