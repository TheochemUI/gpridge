# /// script
# requires-python = ">=3.11"
# dependencies = ["ase", "chemparseplot[plot]>=1.14.1,<2", "gpridge>=1,<2", "numpy"]
# ///
"""Render the 2D test potentials used in the GPRidge tutorials."""

import argparse
from pathlib import Path

import gpridge
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.calculators.lj import LennardJones
from band_examples import standard_band
from chemparseplot.plot.neb import plot_landscape_path_overlay
from chemparseplot.plot.theme import get_theme, setup_global_theme
from gpridge.gp import GaussianProcess
from matplotlib.ticker import MaxNLocator


def coordinates(x_range, y_range):
    x, y = np.meshgrid(np.linspace(*x_range, 45), np.linspace(*y_range, 45))
    return np.column_stack((x.ravel(), y.ravel()))


def panel(ax, grid, values, trace, trace_values, energy_label, bounds=None):
    cb = plot_landscape_path_overlay(
        ax,
        *trace.T,
        trace_values,
        "ruhi_diverging",
        energy_label,
        project_path=False,
        all_r=grid[:, 0],
        all_p=grid[:, 1],
        all_z=values,
    )
    if bounds is None:
        bounds = (values.min(), values.max())
    for layer in ax.collections:
        layer.set_clim(*bounds)
    cb.mappable.set_clim(*bounds)
    cb.locator = MaxNLocator(nbins=6)
    cb.update_ticks()
    ax.set_xlim(grid[:, 0].min(), grid[:, 0].max())
    ax.set_ylim(grid[:, 1].min(), grid[:, 1].max())


def muller_brown():
    band = standard_band()
    trace = np.array(
        [band.image_positions(i) for i in range(len(band.image_energies()))]
    )
    trace_values = np.asarray(band.image_energies())
    grid = coordinates((-1.35, 0.9), (-0.1, 1.9))
    values = np.array([gpridge.potential_muller_brown(point)[0] for point in grid])
    zero = trace_values[0]
    fig, ax = plt.subplots(figsize=(7.1, 5.5), layout="constrained")
    panel(
        ax,
        grid,
        np.minimum(values - zero, 145),
        trace,
        trace_values - zero,
        "Muller–Brown energy above first endpoint",
    )
    ax.set(xlabel="x", ylabel="y")
    for index, label in ((0, "R"), (np.argmax(trace_values), "SP"), (-1, "P")):
        ax.annotate(
            label,
            trace[index],
            xytext=(7, 7),
            textcoords="offset points",
            bbox={"facecolor": "white", "alpha": 0.86, "edgecolor": "none"},
        )
    return fig


def double_well():
    def energy(points):
        radius = np.linalg.norm(points, axis=1)
        return 4 * (radius - 1) ** 2 * (radius - 2) ** 2

    grid = coordinates((0.8, 2.2), (-0.62, 0.62))
    midpoint = 1.5
    trace = np.array([[1.35, 0.0], [midpoint, 0.0]])
    fig, ax = plt.subplots(figsize=(7.1, 5.0), layout="constrained")
    panel(ax, grid, energy(grid), trace, energy(trace), "Double-well energy (eV)")
    ax.set(xlabel="Moving atom x (Å)", ylabel="Moving atom y (Å)", aspect="equal")
    ax.annotate("Start", (1.35, 0), xytext=(-12, -20), textcoords="offset points")
    ax.annotate("Barrier", (midpoint, 0), xytext=(8, 10), textcoords="offset points")
    return fig


def frozen_layer():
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

    def energy(points):
        values = []
        for x, y in points:
            system.positions[-1, :2] = (x, y)
            values.append(system.get_potential_energy() - zero)
        return np.asarray(values)

    grid = coordinates(
        (1.15 * spacing, 2.85 * spacing), (1.05 * spacing, 1.95 * spacing)
    )
    trace = spacing * np.array([[1.5, 1.5], [2.0, 1.5], [2.5, 1.5]])
    fig, ax = plt.subplots(figsize=(7.1, 4.8), layout="constrained")
    values = energy(grid)
    panel(ax, grid, values, trace, energy(trace), "Energy relative to the layer")
    ax.set(
        xlabel="Adatom x (LJ length units)",
        ylabel="Adatom y (LJ length units)",
        aspect="equal",
    )
    for point, label in zip(trace, ("Hollow", "Bridge", "Hollow"), strict=True):
        ax.annotate(
            label,
            point,
            xytext=(0, 9),
            ha="center",
            textcoords="offset points",
            bbox={"facecolor": "white", "alpha": 0.86, "edgecolor": "none"},
        )
    return fig


def trained_gp():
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
    grid = coordinates((1.0, 1.52), (-0.43, 0.43))
    true = []
    predicted = []
    for x, y in grid:
        sample.positions[1] = (x, y, 0)
        true.append(sample.get_potential_energy())
        predicted.append(gp.energy(sample.positions))
    true = np.array(true)
    predicted = np.array(predicted)
    trace = np.column_stack((training, np.zeros(len(training))))
    trace_values = np.asarray(gp.training_set.energies)
    bounds = (min(true.min(), predicted.min()), max(true.max(), predicted.max()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained", sharey=True)
    for ax, values, title in zip(
        axes,
        (true, predicted),
        ("Lennard–Jones oracle", "GP posterior mean"),
        strict=True,
    ):
        panel(ax, grid, values, trace, trace_values, "Energy (eV)", bounds=bounds)
        ax.set(title=title, xlabel="Moving atom x (Å)")
    axes[0].set_ylabel("Moving atom y (Å)")
    return fig


def main():
    plots = {
        "frozen-layer": frozen_layer,
        "muller-brown": muller_brown,
        "double-well": double_well,
        "gp-fit": trained_gp,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=plots)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    setup_global_theme(get_theme("ruhi"))
    figure = plots[args.figure]()
    figure.savefig(args.output, dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
