# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "ase",
#     "chemparseplot[plot]>=1.14,<2",
#     "numpy",
#     "readcon-chemfiles>=0.23.2,<0.24",
#     "rgpycrumbs>=1.14,<2",
#     "scipy",
# ]
# ///
"""Plot a pentamer band from GPRidge's CON output or any binding example."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import readcon
from ase import Atoms
from chemparseplot.plot.neb import plot_energy_path, plot_landscape_path_overlay
from rgpycrumbs.geom.analysis import analyze_structure


def read_band(path):
    if path.suffix == ".con":
        frames = readcon.read_con(str(path))
        energies = np.array([frame.energy for frame in frames], dtype=float)
        positions = np.array([frame.coords_array() for frame in frames]).reshape(
            len(frames), 5, 3
        )
    else:
        data = np.loadtxt(path, ndmin=2)
        if data.shape[1] != 16:
            raise ValueError("each band row needs an energy and 15 coordinates")
        energies = data[:, 0]
        positions = data[:, 1:].reshape(len(data), 5, 3)
    if len(energies) < 2 or not np.isfinite(energies).all():
        raise ValueError("use a GPRidge band with at least two stored image energies")
    return energies - energies[0], positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("band", type=Path)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    try:
        energies, positions = read_band(args.band)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    flattened = positions.reshape(len(positions), -1)
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(flattened, axis=0), axis=1))]
    saddle = int(np.argmax(energies))
    color = "#136f63"
    fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
    plot_energy_path(ax, length, energies, None, color, 1, 2, method="none")
    ax.set(xlabel="Distance along the band (Å)", ylabel="Energy above reactant (eV)")
    ax.margins(y=0.12)
    ax.annotate(
        f"{energies[saddle]:.4f} eV",
        (length[saddle], energies[saddle]),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
    )
    fig.savefig(args.output / "profile.png", dpi=200)
    plt.close(fig)

    pair_distances = []
    for image in positions:
        distances, *_ = analyze_structure(Atoms("Ne5", positions=image))
        pair_distances.append((distances[0, 1], distances[3, 4]))
    axial_reactant, axial_product = np.asarray(pair_distances).T
    fig, ax = plt.subplots(figsize=(5.5, 4.2), layout="constrained")
    plot_landscape_path_overlay(
        ax,
        axial_reactant,
        axial_product,
        energies,
        "viridis",
        "Energy above reactant (eV)",
        project_path=False,
    )
    ax.set(xlabel="Atom 0–1 distance (Å)", ylabel="Atom 3–4 distance (Å)")
    ax.set_aspect("equal")
    ax.margins(0.17)
    labels = [
        (0, "Reactant", (0, -16)),
        (saddle, "Saddle", (19, 9)),
        (-1, "Product", (0, 8)),
    ]
    for i, name, offset in labels:
        ax.annotate(
            name,
            (axial_reactant[i], axial_product[i]),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            zorder=50,
        )
    fig.savefig(args.output / "path-2d.png", dpi=200)
    plt.close(fig)
    print(f"{len(energies)} images, barrier {energies[saddle]:.4f} eV")


if __name__ == "__main__":
    main()
