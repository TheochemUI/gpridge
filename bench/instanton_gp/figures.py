#!/usr/bin/env python3
"""Vector figures at the two JCTC column widths."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(
    os.environ.get("INSTANTON_GP_OUT", str(Path(__file__).resolve().parent / "out"))
)
OUT = Path(
    os.environ.get(
        "INSTANTON_GP_FIGURES", str(Path(__file__).resolve().parent / "figures")
    )
)


def load(name):
    return json.loads((RESULTS / name).read_text())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells = [
        ("300 K\nspectral", load("spectral_300.json")),
        ("300 K\nspectral+GP", load("spectral_gp_300.json")),
        ("150 K\nspectral", load("spectral_150.json")),
        ("150 K\nspectral+GP", load("spectral_gp_150.json")),
    ]
    labels = [c[0] for c in cells]
    hess = [c[1]["calls"]["hessian"] for c in cells]
    walls = [c[1]["wall_seconds"]["median"] for c in cells]
    lows = [c[1]["wall_seconds"]["median"] - c[1]["wall_seconds"]["low"] for c in cells]
    highs = [
        c[1]["wall_seconds"]["high"] - c[1]["wall_seconds"]["median"] for c in cells
    ]
    for width, tag in ((3.25, "col"), (7.0, "full")):
        fig, axes = plt.subplots(1, 2, figsize=(width, 2.4))
        axes[0].bar(range(4), hess, color=["#4c4c4c", "#1f4e79", "#4c4c4c", "#1f4e79"])
        axes[0].set_xticks(range(4), labels, fontsize=7)
        axes[0].set_ylabel("True Hessian geometries")
        axes[0].set_title("H + CH$_4$, CBE")
        axes[1].bar(
            range(4),
            walls,
            yerr=[lows, highs],
            capsize=3,
            color=["#4c4c4c", "#1f4e79", "#4c4c4c", "#1f4e79"],
        )
        axes[1].set_xticks(range(4), labels, fontsize=7)
        axes[1].set_ylabel("Wall time (s)")
        axes[1].set_title("Median of 11, 95% interval")
        fig.tight_layout()
        fig.savefig(OUT / f"cbe_calls_{tag}.pdf")
        plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
