# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["ase", "chemparseplot[plot]>=1.19.0,<2", "gpridge>=1,<2", "numpy", "scipy"]
# ///
"""Render the 2D test potentials used in the GPRidge tutorials."""

from __future__ import annotations

import argparse
from pathlib import Path

import gpridge
import matplotlib as mpl
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.calculators.lj import LennardJones
from band_examples import standard_band
from chemparseplot.plot.neb_map import _INK, _PAPER, _RED, _TERRAIN, _WHITE, _font
from chemparseplot.plot.theme import RUHI_DARK_THEME, PlotTheme, save_web_pair
from gpridge.gp import GaussianProcess
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def _grid(x_range, y_range, n=101):
    xs = np.linspace(*x_range, n)
    ys = np.linspace(*y_range, n)
    return np.meshgrid(xs, ys)


def _theme_rc(theme: PlotTheme):
    return {
        "font.family": _font(),
        "font.size": 11,
        "text.color": theme.textcolor,
        "axes.labelcolor": theme.textcolor,
        "axes.labelsize": 11.5,
        "axes.titlesize": 12.5,
        "axes.titlecolor": theme.textcolor,
        "axes.edgecolor": theme.gridcolor,
        "axes.facecolor": theme.facecolor,
        "xtick.color": theme.edgecolor,
        "ytick.color": theme.edgecolor,
        "legend.frameon": False,
    }


def _draw_surface(ax, xx, yy, zz, norm, theme: PlotTheme):
    levels = np.linspace(norm.vmin, norm.vmax, 32)
    ax.contourf(
        xx,
        yy,
        np.clip(zz, norm.vmin, norm.vmax),
        levels=levels,
        cmap=_TERRAIN,
        norm=norm,
        extend="both",
        zorder=1,
    )
    ax.contour(
        xx,
        yy,
        zz,
        levels=np.linspace(norm.vmin, norm.vmax, 18)[1:-1],
        colors=_INK,
        alpha=0.28,
        linewidths=0.5,
        zorder=2,
    )
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color(theme.gridcolor)
    ax.tick_params(length=3, width=0.8, pad=4)


def _draw_path(ax, trace, badges=()):
    ax.plot(
        trace[:, 0],
        trace[:, 1],
        color=_INK,
        lw=2.1,
        zorder=5,
        solid_capstyle="round",
        path_effects=[path_effects.withStroke(linewidth=4.6, foreground=_WHITE)],
    )
    ax.scatter(
        trace[:, 0],
        trace[:, 1],
        s=32,
        facecolor=_WHITE,
        edgecolors=_INK,
        linewidths=1.25,
        zorder=6,
    )
    for idx, symbol, color in badges:
        ax.scatter(
            trace[idx, 0],
            trace[idx, 1],
            s=84,
            marker=symbol,
            color=color,
            edgecolors=_WHITE,
            linewidths=1.5,
            zorder=8,
            path_effects=[path_effects.withStroke(linewidth=2.9, foreground=_INK)],
        )


def _tag(ax, xy, text, xytext, theme: PlotTheme, *, ha="left"):
    ax.annotate(
        text,
        xy,
        xytext=xytext,
        textcoords="offset points",
        ha=ha,
        va="center",
        fontsize=10.5,
        weight="bold",
        color=theme.textcolor,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": theme.facecolor,
            "edgecolor": theme.gridcolor,
            "alpha": 0.92,
            "linewidth": 0.9,
        },
        zorder=10,
    )


def _colorbar(fig, target_ax, norm, label, theme: PlotTheme):
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=_TERRAIN),
        ax=target_ax,
        fraction=0.046,
        pad=0.03,
    )
    cb.locator = MaxNLocator(6)
    cb.update_ticks()
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9.8, length=3, colors=theme.edgecolor)
    cb.set_label(label, color=theme.textcolor, labelpad=8)
    return cb


def muller_brown(theme: PlotTheme = _PAPER):
    band = standard_band()
    trace = np.array(
        [band.image_positions(i) for i in range(len(band.image_energies()))]
    )
    trace_values = np.asarray(band.image_energies())
    xx, yy = _grid((-1.35, 0.9), (-0.1, 1.9), n=121)
    pts = np.column_stack((xx.ravel(), yy.ravel()))
    values = np.array([gpridge.potential_muller_brown(point)[0] for point in pts])
    zero = float(trace_values[0])
    zz = np.minimum(values - zero, 145.0).reshape(xx.shape)
    norm = Normalize(float(zz.min()), 145.0)
    saddle = int(np.argmax(trace_values))

    with mpl.rc_context(_theme_rc(theme)):
        fig, ax = plt.subplots(
            figsize=(7.6, 5.7), layout="constrained", facecolor=theme.facecolor
        )
        _draw_surface(ax, xx, yy, zz, norm, theme)
        _draw_path(
            ax,
            trace,
            badges=(
                (0, "o", "#155578"),
                (saddle, "D", _RED),
                (len(trace) - 1, "s", "#116456"),
            ),
        )
        _tag(ax, trace[0], "R", (10, -10), theme)
        _tag(ax, trace[saddle], "SP", (10, 10), theme)
        _tag(ax, trace[-1], "P", (10, 8), theme)
        ax.set(xlabel="x", ylabel="y")
        ax.set_title(
            "Müller–Brown potential with converged NEB band",
            loc="left",
            family="STIXGeneral",
            fontsize=15.5,
            weight="bold",
            pad=10,
        )
        _colorbar(fig, ax, norm, "Energy above reactant (reduced units)", theme)
        return fig


def double_well(theme: PlotTheme = _PAPER):
    def energy(points):
        radius = np.linalg.norm(points, axis=1)
        return 4.0 * (radius - 1.0) ** 2 * (radius - 2.0) ** 2

    xx, yy = _grid((0.8, 2.2), (-0.62, 0.62), n=121)
    pts = np.column_stack((xx.ravel(), yy.ravel()))
    zz = energy(pts).reshape(xx.shape)
    norm = Normalize(float(zz.min()), float(zz.max()))
    midpoint = 1.5
    trace = np.array([[1.35, 0.0], [midpoint, 0.0]])

    with mpl.rc_context(_theme_rc(theme)):
        fig, ax = plt.subplots(
            figsize=(7.6, 5.2), layout="constrained", facecolor=theme.facecolor
        )
        _draw_surface(ax, xx, yy, zz, norm, theme)
        _draw_path(ax, trace, badges=((0, "o", "#155578"), (1, "D", _RED)))
        _tag(ax, trace[0], "Start", (-8, -22), theme, ha="center")
        _tag(ax, trace[1], "Barrier", (10, 16), theme, ha="left")
        ax.set(
            xlabel="Moving atom x  (Å)",
            ylabel="Moving atom y  (Å)",
            aspect="equal",
        )
        ax.set_title(
            "Radial double-well slice and dimer start",
            loc="left",
            family="STIXGeneral",
            fontsize=15.5,
            weight="bold",
            pad=10,
        )
        _colorbar(fig, ax, norm, "Double-well energy  (eV)", theme)
        return fig


def frozen_layer(theme: PlotTheme = _PAPER):
    spacing = 2 ** (1 / 6)
    layer = np.array(
        [(i * spacing, j * spacing, 0.0) for j in range(4) for i in range(5)]
    )
    calculator = LennardJones(epsilon=1.0, sigma=1.0, rc=15.0)
    substrate = Atoms("Ne20", positions=layer, calculator=calculator)
    zero = substrate.get_potential_energy()
    system = Atoms(
        "Ne21", positions=np.vstack((layer, [0, 0, 0.8])), calculator=calculator
    )

    xx, yy = _grid(
        (1.15 * spacing, 2.85 * spacing), (1.05 * spacing, 1.95 * spacing), n=65
    )
    pts = np.column_stack((xx.ravel(), yy.ravel()))
    values = np.empty(len(pts), dtype=float)
    for idx, (x, y) in enumerate(pts):
        system.positions[-1, :2] = (x, y)
        values[idx] = system.get_potential_energy() - zero
    zz = values.reshape(xx.shape)
    norm = Normalize(float(zz.min()), float(zz.max()))
    trace = spacing * np.array([[1.5, 1.5], [2.0, 1.5], [2.5, 1.5]])

    with mpl.rc_context(_theme_rc(theme)):
        fig, ax = plt.subplots(
            figsize=(8.2, 4.35), layout="constrained", facecolor=theme.facecolor
        )
        _draw_surface(ax, xx, yy, zz, norm, theme)
        _draw_path(
            ax,
            trace,
            badges=((0, "o", "#155578"), (1, "D", _RED), (2, "s", "#116456")),
        )
        for point, label in zip(trace, ("Hollow", "Bridge", "Hollow"), strict=True):
            _tag(ax, point, label, (0, 18), theme, ha="center")
        ax.set(
            xlabel="Adatom x  (LJ length units)",
            ylabel="Adatom y  (LJ length units)",
            aspect="equal",
        )
        ax.set_title(
            "Adatom slice over frozen 5×4 Lennard-Jones layer (z = 0.8)",
            loc="left",
            family="STIXGeneral",
            fontsize=15.0,
            weight="bold",
            pad=10,
        )
        _colorbar(fig, ax, norm, "Energy relative to layer  (reduced units)", theme)
        return fig


def trained_gp(theme: PlotTheme = _PAPER):
    template = Atoms(
        "Ar2",
        positions=[[0, 0, 0], [1.2, 0, 0]],
        cell=np.eye(3) * 8,
        pbc=True,
    )
    parameters = gpridge.default_gpr_parameters()
    parameters["max_iter"] = 0
    gp = GaussianProcess(template_atoms=template, gpr_params=parameters)
    oracle = LennardJones()
    training = (1.05, 1.15, 1.3, 1.5)
    sample = template.copy()
    sample.calc = oracle
    for distance in training:
        sample.positions[1, 0] = distance
        gp.observe(sample)
    gp.fit()

    xx, yy = _grid((1.0, 1.52), (-0.43, 0.43), n=65)
    pts = np.column_stack((xx.ravel(), yy.ravel()))
    true = np.empty(len(pts), dtype=float)
    predicted = np.empty(len(pts), dtype=float)
    for idx, (x, y) in enumerate(pts):
        sample.positions[1] = (x, y, 0.0)
        true[idx] = sample.get_potential_energy()
        predicted[idx] = gp.energy(sample.positions)
    z_true = true.reshape(xx.shape)
    z_pred = predicted.reshape(xx.shape)
    trace = np.column_stack((training, np.zeros(len(training))))
    lo = float(min(z_true.min(), z_pred.min()))
    hi = float(max(z_true.max(), z_pred.max()))
    norm = Normalize(lo, hi)

    with mpl.rc_context(_theme_rc(theme)):
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(9.6, 5.4),
            layout="constrained",
            sharey=True,
            facecolor=theme.facecolor,
        )
        fig.get_layout_engine().set(rect=(0.0, 0.08, 1.0, 0.80), w_pad=0.08)
        for ax, zz, subtitle in zip(
            axes,
            (z_true, z_pred),
            ("Lennard–Jones oracle", "GP posterior mean"),
            strict=True,
        ):
            _draw_surface(ax, xx, yy, zz, norm, theme)
            ax.plot(
                trace[:, 0],
                trace[:, 1],
                color=_INK,
                lw=1.9,
                zorder=5,
                path_effects=[
                    path_effects.withStroke(linewidth=4.2, foreground=_WHITE)
                ],
            )
            ax.scatter(
                trace[:, 0],
                trace[:, 1],
                s=54,
                facecolor=_WHITE,
                edgecolors=_INK,
                linewidths=1.4,
                zorder=7,
            )
            ax.set_title(subtitle, loc="left", fontsize=12.5, weight="bold", pad=6)
            ax.set_xlabel("Moving atom x  (Å)")
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
        axes[0].set_ylabel("Moving atom y  (Å)")

        fig.suptitle(
            "Conditioned Gaussian process vs. Lennard–Jones pair oracle",
            x=0.02,
            y=0.955,
            ha="left",
            family="STIXGeneral",
            fontsize=15.5,
            weight="bold",
        )
        handle = Line2D(
            [],
            [],
            marker="o",
            markerfacecolor=_WHITE,
            markeredgecolor=_INK,
            markeredgewidth=1.3,
            color=theme.textcolor,
            lw=1.6,
            markersize=6.5,
            label="4 training geometries (energy + forces)",
        )
        fig.legend(
            handles=[handle],
            loc="lower center",
            bbox_to_anchor=(0.46, 0.015),
            frameon=False,
            fontsize=10.5,
        )
        _colorbar(fig, axes, norm, "Energy  (eV)", theme)
        return fig


def main():
    plots = {
        "frozen-layer": frozen_layer,
        "muller-brown": muller_brown,
        "double-well": double_well,
        "gp-fit": trained_gp,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=(*plots, "all"))
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--web-pair",
        action="store_true",
        help="write print PDF plus light/dark web PNGs (-web.png, -web-dark.png)",
    )
    args = parser.parse_args()

    targets = (
        list(plots.items())
        if args.figure == "all"
        else [(args.figure, plots[args.figure])]
    )
    if args.web_pair or args.figure == "all":
        out_dir = args.output
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, fn in targets:
            stem = out_dir / name
            fig = fn(_PAPER)
            try:
                fig.savefig(
                    stem.with_suffix(".pdf"), dpi=210, facecolor=fig.get_facecolor()
                )
                fig.savefig(
                    stem.with_suffix(".png"), dpi=200, facecolor=fig.get_facecolor()
                )
            finally:
                plt.close(fig)
            save_web_pair(
                lambda t, _fn=fn: _fn(_PAPER if t.name == "ruhi" else t),
                stem,
                dpi=120,
                light=_PAPER,
                dark=RUHI_DARK_THEME,
            )
    else:
        _, fn = targets[0]
        fig = fn(_PAPER)
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.output, dpi=180, facecolor=fig.get_facecolor())
        finally:
            plt.close(fig)


if __name__ == "__main__":
    main()
