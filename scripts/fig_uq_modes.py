#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
# See LICENSE for details.
"""
Generate figures for the JCIM paper comparing uncertainty-quantification
(UQ) modes in gpr_optim on PET-MAD d016:

  - MAP (point estimate, no posterior over hyperparameters)
  - LAPLACE-SLICE (CCD-INLA mixture; full Bayesian baseline)
  - PSIS-Laplace (random IS draws; np-fragile, deprecated)
  - PSIS-deterministic (axial CCD grid; np-reproducible)
  - INLA-Delta (analytical Gaussian-mode INLA; np-reproducible, fast)

Reads bench_data/inla_delta/summary.txt produced by
scripts/bench_inla_delta.sh and writes paper-ready PDF figures into
the JCIM paper figures/ directory.

Usage:
  pixi run -e symbolic python scripts/fig_uq_modes.py [--out PATH]
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Dict, List, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

# rgoswami palette (per ~/.claude/graphviz-style.md)
COLOR = {
    "map": "#004D40",  # teal (reference)
    "laplace-slice": "#7E57C2",  # purple
    "psis": "#FF655D",  # coral
    "delta": "#F1DB4B",  # yellow (the new contender)
}
LABEL = {
    "map": "MAP",
    "laplace-slice": "LAPLACE-CCD",
    "psis": "PSIS-deterministic",
    "delta": "INLA-Delta",
}
FONT = "Jost"


def parse_summary(path: pathlib.Path) -> List[dict]:
    """Read scripts/bench_inla_delta.sh summary file."""
    if not path.exists():
        sys.exit(f"summary not found: {path}")
    rows = []
    with path.open() as fh:
        header = None
        for line in fh:
            cols = line.split()
            if not cols:
                continue
            if cols[0] == "config":
                header = cols
                continue
            if header is None:
                continue
            row = dict(zip(header, cols))
            try:
                row["np"] = int(row["np"])
                row["rep"] = int(row["rep"])
                row["wall_s"] = (
                    float(row["wall_s"]) if row["wall_s"] != "TIMEOUT" else float("nan")
                )
                row["endpoint_eV"] = (
                    float(row["endpoint_eV"])
                    if row["endpoint_eV"] != "NA"
                    else float("nan")
                )
                row["n_img"] = int(row["n_img"]) if row["n_img"] != "NA" else -1
            except ValueError:
                continue
            rows.append(row)
    return rows


def aggregate(rows: List[dict]) -> Dict[Tuple[str, int], dict]:
    """Mean wall and endpoint across reps for each (config, np)."""
    out: Dict[Tuple[str, int], dict] = {}
    keys = {(r["config"], r["np"]) for r in rows}
    for k in keys:
        same = [r for r in rows if (r["config"], r["np"]) == k]
        wall = np.array([r["wall_s"] for r in same])
        ep = np.array([r["endpoint_eV"] for r in same])
        nim = np.array([r["n_img"] for r in same])
        out[k] = {
            "wall_mean": float(np.nanmean(wall)),
            "wall_std": float(np.nanstd(wall)),
            "endpoint_mean": float(np.nanmean(ep)),
            "endpoint_std": float(np.nanstd(ep)),
            "n_img_mean": float(np.nanmean(nim)),
        }
    return out


def fig_wall_npscan(agg, out_path: pathlib.Path) -> None:
    """Wall vs np for each config; reference line at MAP wall."""
    nps = sorted({k[1] for k in agg})
    configs = ["map", "psis", "delta"]
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for cfg in configs:
        if cfg not in {k[0] for k in agg}:
            continue
        walls = [agg.get((cfg, np_), {}).get("wall_mean", float("nan")) for np_ in nps]
        errs = [agg.get((cfg, np_), {}).get("wall_std", 0.0) for np_ in nps]
        ax.errorbar(
            nps,
            walls,
            yerr=errs,
            marker="o",
            linewidth=1.5,
            markersize=6,
            color=COLOR.get(cfg, "black"),
            label=LABEL.get(cfg, cfg),
            capsize=3,
        )
    ax.set_xlabel("MPI ranks", fontname=FONT, fontsize=11)
    ax.set_ylabel("Saddle-search wall (s)", fontname=FONT, fontsize=11)
    ax.set_xticks(nps)
    ax.set_xticklabels([str(n) for n in nps])
    ax.legend(prop={"family": FONT, "size": 9}, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontname(FONT)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def fig_drift_vs_skip(agg, out_path: pathlib.Path) -> None:
    """Endpoint drift (vs MAP) vs n_img (force-call count)."""
    nps = sorted({k[1] for k in agg})
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    map_endpoints = {
        np_: agg.get(("map", np_), {}).get("endpoint_mean", float("nan")) for np_ in nps
    }
    for cfg in ["map", "psis", "delta"]:
        if cfg not in {k[0] for k in agg}:
            continue
        skip_xs, drift_ys = [], []
        for np_ in nps:
            entry = agg.get((cfg, np_), {})
            if not entry:
                continue
            ref = map_endpoints.get(np_, float("nan"))
            if np.isnan(ref) or np.isnan(entry["endpoint_mean"]):
                continue
            skip_xs.append(entry["n_img_mean"])
            drift_ys.append((entry["endpoint_mean"] - ref) * 1e3)  # eV -> meV
        ax.scatter(
            skip_xs,
            drift_ys,
            marker="o",
            s=80,
            color=COLOR.get(cfg, "black"),
            label=LABEL.get(cfg, cfg),
        )
    ax.axhline(0, color="#004D40", linestyle=":", linewidth=0.8)
    ax.axhspan(-1.0, 1.0, color="#004D40", alpha=0.08, label="±1 meV chemical accuracy")
    ax.set_xlabel("Accurate force calls (n_img)", fontname=FONT, fontsize=11)
    ax.set_ylabel("Endpoint drift vs MAP (meV)", fontname=FONT, fontsize=11)
    ax.legend(prop={"family": FONT, "size": 9}, frameon=False, loc="best")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontname(FONT)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=pathlib.Path,
        default=pathlib.Path("bench_data/inla_delta/summary.txt"),
        help="Path to bench_inla_delta.sh summary file",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("bench_data/inla_delta/figures"),
        help=(
            "Directory to write paper-ready PDF figures. Default is the "
            "in-tree bench_data/inla_delta/figures/; the JCIM build copies "
            "from there into TeX/gpr_optim_jcim/src/figures/ at paper-build "
            "time."
        ),
    )
    args = parser.parse_args()

    rows = parse_summary(args.summary)
    if not rows:
        sys.exit(f"no rows parsed from {args.summary}")
    agg = aggregate(rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_wall_npscan(agg, args.out_dir / "uq_modes_wall_npscan.pdf")
    fig_drift_vs_skip(agg, args.out_dir / "uq_modes_drift_vs_skip.pdf")


if __name__ == "__main__":
    main()
