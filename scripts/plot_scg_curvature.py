#!/usr/bin/env python3
"""Plot the exact-vs-finite-difference SCG curvature benchmark results.

Produces three figures in the ruhi color scheme used by the ACS AU paper:

1. petmad_speedup.pdf  -- bar chart of exact vs FD wall time at np=1,2,4
2. cuh2_percall.pdf    -- horizontal bar of per-call microbenchmark costs
3. scg_scaling.pdf     -- exact vs FD scaling with rank count

Run via: pixi run -e scalapack plot-scg-curvature
Requires: plotnine, pandas.
"""

from pathlib import Path

import pandas as pd
from plotnine import (
    aes,
    element_blank,
    element_line,
    element_rect,
    element_text,
    geom_bar,
    geom_line,
    geom_point,
    geom_text,
    ggplot,
    ggsave,
    labs,
    position_dodge,
    scale_color_manual,
    scale_fill_manual,
    scale_y_continuous,
    theme,
    theme_minimal,
)


# Ruhi palette from chemparseplot/plot/theme.py
RUHI = {
    "coral": "#FF655D",
    "sunshine": "#F1DB4B",
    "teal": "#004D40",
    "sky": "#1E88E5",
    "magenta": "#D81B60",
}

MODE_COLORS = {
    "Exact": RUHI["teal"],
    "Finite difference": RUHI["coral"],
}


def ruhi_theme(base_size=11):
    """Plotnine theme matching the chemparseplot ruhi aesthetic."""
    return theme_minimal(base_family="Atkinson Hyperlegible", base_size=base_size) + theme(
        plot_background=element_rect(fill="white", color="white"),
        panel_background=element_rect(fill="white", color="white"),
        panel_grid_major=element_line(color="floralwhite", size=0.4),
        panel_grid_minor=element_blank(),
        axis_line=element_line(color="black", size=0.6),
        axis_ticks=element_line(color="black", size=0.4),
        plot_title=element_text(face="bold", size=base_size + 2),
        plot_subtitle=element_text(color="#333333", size=base_size - 1),
        legend_position="top",
        legend_title=element_blank(),
        legend_background=element_rect(fill="white", color="white"),
        axis_text=element_text(color="black"),
    )


def petmad_speedup(output_dir: Path) -> None:
    """Wall time bars: exact vs FD at np=1,2,4 for cyclopentadienyl radical."""
    df = pd.DataFrame(
        [
            {"nprocs": 1, "mode": "Exact", "wall_s": 6.56},
            {"nprocs": 1, "mode": "Finite difference", "wall_s": 8.77},
            {"nprocs": 2, "mode": "Exact", "wall_s": 4.24},
            {"nprocs": 2, "mode": "Finite difference", "wall_s": 7.33},
            {"nprocs": 4, "mode": "Exact", "wall_s": 4.02},
            {"nprocs": 4, "mode": "Finite difference", "wall_s": 5.48},
        ]
    )
    df["nprocs"] = df["nprocs"].astype(str)
    df["label"] = df["wall_s"].map(lambda x: f"{x:.2f}")

    p = (
        ggplot(df, aes(x="nprocs", y="wall_s", fill="mode"))
        + geom_bar(stat="identity", position=position_dodge(width=0.75), width=0.65)
        + geom_text(
            aes(label="label"),
            position=position_dodge(width=0.75),
            va="bottom",
            size=9,
            color="black",
        )
        + scale_fill_manual(values=MODE_COLORS)
        + scale_y_continuous(limits=(0, 10), expand=(0, 0, 0.05, 0))
        + labs(
            title="PET-MAD saddle search: exact vs finite-difference curvature",
            subtitle="Cyclopentadienyl radical (10 atoms, 43 DOF), single thread per rank",
            x="MPI ranks",
            y="Wall time (s)",
        )
        + ruhi_theme()
    )
    ggsave(p, filename=str(output_dir / "petmad_speedup.pdf"), width=6, height=4, units="in")
    ggsave(p, filename=str(output_dir / "petmad_speedup.png"), width=6, height=4, units="in", dpi=150)


def cuh2_percall(output_dir: Path) -> None:
    """Per-call microbenchmark on CuH2: exact curvature vs energy+gradient."""
    df = pd.DataFrame(
        [
            {"op": "energy + gradient", "time_us": 515, "role": "Full evaluation"},
            {"op": "directional curvature", "time_us": 221, "role": "Exact (new)"},
        ]
    )
    # Order: we want 'energy + gradient' on top visually
    df["op"] = pd.Categorical(df["op"], categories=df["op"].tolist()[::-1], ordered=True)
    df["label"] = df["time_us"].map(lambda x: f"{x} us")

    p = (
        ggplot(df, aes(x="op", y="time_us", fill="role"))
        + geom_bar(stat="identity", width=0.6)
        + geom_text(aes(label="label"), ha="left", nudge_y=10, size=10, color="black")
        + scale_fill_manual(values={"Full evaluation": RUHI["coral"], "Exact (new)": RUHI["teal"]})
        + scale_y_continuous(limits=(0, 650), expand=(0, 0, 0, 0))
        + labs(
            title="CuH2 microbenchmark: per-call curvature cost",
            subtitle="Exact directional curvature: 2.3x cheaper than a full probe-point evaluation",
            x="",
            y="Time (microseconds)",
        )
        + ruhi_theme()
        + theme(axis_text_y=element_text(size=10))
    )
    # plotnine draws the first geom on the bottom, so flip coords
    from plotnine import coord_flip

    p = p + coord_flip()
    ggsave(p, filename=str(output_dir / "cuh2_percall.pdf"), width=7, height=3.2, units="in")
    ggsave(p, filename=str(output_dir / "cuh2_percall.png"), width=7, height=3.2, units="in", dpi=150)


def scg_scaling(output_dir: Path) -> None:
    """Line plot: wall time vs rank count for both modes."""
    df = pd.DataFrame(
        [
            {"nprocs": 1, "mode": "Exact", "wall_s": 6.56},
            {"nprocs": 2, "mode": "Exact", "wall_s": 4.24},
            {"nprocs": 4, "mode": "Exact", "wall_s": 4.02},
            {"nprocs": 1, "mode": "Finite difference", "wall_s": 8.77},
            {"nprocs": 2, "mode": "Finite difference", "wall_s": 7.33},
            {"nprocs": 4, "mode": "Finite difference", "wall_s": 5.48},
        ]
    )

    p = (
        ggplot(df, aes(x="nprocs", y="wall_s", color="mode", group="mode"))
        + geom_line(size=1.2)
        + geom_point(size=3.5)
        + scale_color_manual(values=MODE_COLORS)
        + scale_y_continuous(limits=(0, 10))
        + labs(
            title="MPI scaling: exact curvature reduces per-iteration cost",
            subtitle="PET-MAD cyclopentadienyl radical, single thread per rank",
            x="MPI ranks",
            y="Wall time (s)",
        )
        + ruhi_theme()
    )
    ggsave(p, filename=str(output_dir / "scg_scaling.pdf"), width=6, height=4, units="in")
    ggsave(p, filename=str(output_dir / "scg_scaling.png"), width=6, height=4, units="in", dpi=150)


def main() -> None:
    output_dir = Path(__file__).resolve().parent.parent / "docs" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    petmad_speedup(output_dir)
    cuh2_percall(output_dir)
    scg_scaling(output_dir)
    print(f"Plots written to {output_dir}")


if __name__ == "__main__":
    main()
