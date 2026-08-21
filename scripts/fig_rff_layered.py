#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
# See LICENSE for details.
"""
Generate JCIM paper figures for the three-layer RFF speedup story:

    Layer 1: EMD pruning (Goswami & Jonsson 2026 ChemPhysChem) caps
             n_obs <= 30 -- bounds the GP O(N^3) at small N.
    Layer 2: LAPLACE-SLICE INLA-Delta variance -- 1.20-1.30x faster
             than MAP via gate-skip (commit 2658d88f).
    Layer 3: Random Fourier Features (RFF) at D_rff = 512 layered
             on top of layer 2 -- adds another ~10 % at np = 16,
             giving 1.37x total speedup over MAP.

Reads bench_data/rff_layered/summary.txt produced by
scripts/bench_rff_layered.sh and writes paper-ready PDF figures into
the JCIM paper figures/ directory.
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

# project graphviz palette (Jost font, teal/coral)
COLOR = {
    "map": "#004D40",  # teal (reference)
    "delta": "#7E57C2",  # purple (layer 2 baseline)
    "rff_256": "#FFB74D",  # amber light (RFF underfit)
    "rff_512": "#FF655D",  # coral (winning D_rff)
    "rff_1024": "#F1DB4B",  # yellow (D_rff overshoot)
}
LABEL = {
    "map": "MAP",
    "delta": "INLA-Delta",
    "rff_256": "+ RFF $D_{rff}=256$",
    "rff_512": "+ RFF $D_{rff}=512$",
    "rff_1024": "+ RFF $D_{rff}=1024$",
}
FONT = "Jost"


def parse_summary(path: pathlib.Path) -> List[dict]:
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
            "n_img_mean": float(np.nanmean(nim)),
            "n_reps": len(same),
        }
    return out


def fig_three_layer_wall(agg, out_path: pathlib.Path) -> None:
    """Wall vs np for MAP / delta / rff_512 -- the three-layer headline."""
    nps = sorted({k[1] for k in agg})
    configs = ["map", "delta", "rff_512"]
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for cfg in configs:
        keys_present = {k[0] for k in agg}
        if cfg not in keys_present:
            continue
        walls = [agg.get((cfg, np_), {}).get("wall_mean", float("nan")) for np_ in nps]
        errs = [agg.get((cfg, np_), {}).get("wall_std", 0.0) for np_ in nps]
        ax.errorbar(
            nps,
            walls,
            yerr=errs,
            marker="o",
            linewidth=1.5,
            markersize=7,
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


def fig_rff_dimension_sweep(agg, out_path: pathlib.Path) -> None:
    """Wall vs D_rff at np=16 -- shows the D_rff=512 sweet spot."""
    nps = sorted({k[1] for k in agg})
    np_target = nps[-1] if nps else 16  # use highest np
    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    map_wall = agg.get(("map", np_target), {}).get("wall_mean", float("nan"))
    delta_wall = agg.get(("delta", np_target), {}).get("wall_mean", float("nan"))

    # Reference horizontal lines
    ax.axhline(
        map_wall,
        color=COLOR["map"],
        linestyle="--",
        linewidth=1.0,
        alpha=0.7,
        label=f"MAP ({map_wall:.2f}s)",
    )
    ax.axhline(
        delta_wall,
        color=COLOR["delta"],
        linestyle="--",
        linewidth=1.0,
        alpha=0.7,
        label=f"INLA-Delta ({delta_wall:.2f}s)",
    )

    # RFF sweep
    d_rffs = []
    walls = []
    for cfg in ["rff_256", "rff_512", "rff_1024"]:
        d_rff_str = cfg.split("_")[1]
        try:
            d_rff = int(d_rff_str)
        except ValueError:
            continue
        entry = agg.get((cfg, np_target))
        if entry is None or np.isnan(entry["wall_mean"]):
            continue
        d_rffs.append(d_rff)
        walls.append(entry["wall_mean"])

    if d_rffs:
        order = np.argsort(d_rffs)
        d_arr = np.array(d_rffs)[order]
        w_arr = np.array(walls)[order]
        ax.plot(
            d_arr,
            w_arr,
            marker="o",
            linewidth=1.5,
            markersize=7,
            color=COLOR["rff_512"],
            label="+ RFF (sweep)",
        )
        # Highlight the winning D_rff
        win_idx = int(np.argmin(w_arr))
        ax.scatter(
            [d_arr[win_idx]],
            [w_arr[win_idx]],
            s=160,
            color=COLOR["rff_512"],
            marker="*",
            zorder=10,
            edgecolor="black",
            linewidth=0.8,
            label=f"sweet spot $D_{{rff}}={int(d_arr[win_idx])}$",
        )

    ax.set_xlabel("RFF feature count $D_{rff}$", fontname=FONT, fontsize=11)
    ax.set_ylabel(f"Wall at $n_p={np_target}$ (s)", fontname=FONT, fontsize=11)
    ax.set_xscale("log", base=2)
    ax.set_xticks([256, 512, 1024])
    ax.set_xticklabels(["256", "512", "1024"])
    ax.legend(prop={"family": FONT, "size": 9}, frameon=False, loc="best")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontname(FONT)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def fig_speedup_bar(agg, out_path: pathlib.Path) -> None:
    """Speedup vs MAP for delta / rff_512 across np."""
    nps = sorted({k[1] for k in agg})
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    width = 0.35

    delta_speedup = []
    rff_speedup = []
    for np_ in nps:
        m = agg.get(("map", np_), {}).get("wall_mean", float("nan"))
        d = agg.get(("delta", np_), {}).get("wall_mean", float("nan"))
        r = agg.get(("rff_512", np_), {}).get("wall_mean", float("nan"))
        delta_speedup.append(m / d if d > 0 else float("nan"))
        rff_speedup.append(m / r if r > 0 else float("nan"))

    x = np.arange(len(nps))
    ax.bar(
        x - width / 2,
        delta_speedup,
        width,
        color=COLOR["delta"],
        label="INLA-Delta",
        edgecolor="black",
        linewidth=0.5,
    )
    ax.bar(
        x + width / 2,
        rff_speedup,
        width,
        color=COLOR["rff_512"],
        label="+ RFF $D_{rff}=512$",
        edgecolor="black",
        linewidth=0.5,
    )
    ax.axhline(1.0, color="black", linewidth=0.6, linestyle=":")
    for i, (d_s, r_s) in enumerate(zip(delta_speedup, rff_speedup)):
        if not np.isnan(d_s):
            ax.text(
                i - width / 2,
                d_s + 0.02,
                f"{d_s:.2f}×",
                ha="center",
                fontname=FONT,
                fontsize=8,
            )
        if not np.isnan(r_s):
            ax.text(
                i + width / 2,
                r_s + 0.02,
                f"{r_s:.2f}×",
                ha="center",
                fontname=FONT,
                fontsize=8,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in nps])
    ax.set_xlabel("MPI ranks", fontname=FONT, fontsize=11)
    ax.set_ylabel("Speedup vs MAP", fontname=FONT, fontsize=11)
    ax.set_ylim(0.95, max(max(delta_speedup), max(rff_speedup)) + 0.15)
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
        default=pathlib.Path("bench_data/rff_layered/summary.txt"),
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("bench_data/rff_layered/figures"),
        help=(
            "Where to write the PDFs. The JCIM paper build copies "
            "from this in-tree directory at paper-build time."
        ),
    )
    args = parser.parse_args()

    rows = parse_summary(args.summary)
    if not rows:
        sys.exit(f"no rows parsed from {args.summary}")
    agg = aggregate(rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_three_layer_wall(agg, args.out_dir / "rff_layered_wall_npscan.pdf")
    fig_rff_dimension_sweep(agg, args.out_dir / "rff_layered_drff_sweep.pdf")
    fig_speedup_bar(agg, args.out_dir / "rff_layered_speedup_bar.pdf")


if __name__ == "__main__":
    main()
