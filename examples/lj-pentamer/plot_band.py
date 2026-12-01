# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "ase",
#     "chemparseplot[plot]>=1.14.1,<2",
#     "jax[cpu]",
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
from ase.calculators.lj import LennardJones
from chemparseplot.parse.projection import compute_projection_basis, project_to_sd
from chemparseplot.plot.neb import (
    plot_energy_path,
    plot_landscape_surface,
    plot_structure_strip,
    profile_strip_payload,
)
from matplotlib.contour import ContourSet
from matplotlib.patches import Polygon
from rgpycrumbs.geom.api.alignment import calculate_rmsd_from_ref
from scipy.spatial import ConvexHull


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


def plot_rmsd_landscape(positions, output):
    structures = [Atoms("Ne5", positions=image) for image in positions]
    calculator = LennardJones(epsilon=1.0, sigma=1.0, rc=15.0)
    reference = structures[0].copy()
    reference.calc = calculator
    zero = reference.get_potential_energy()

    # Sample the oracle to either side of the band by breathing the cluster.
    # These evaluations provide off-path support for the interpolated surface.
    cloud = []
    cloud_energy = []
    scales = np.r_[np.linspace(0.94, 1.0, 6), np.linspace(1.0, 1.08, 6)[1:]]
    for atoms in structures:
        for scale in scales:
            sample = atoms.copy()
            center = sample.positions.mean(axis=0)
            sample.positions = center + scale * (sample.positions - center)
            sample.calc = calculator
            cloud.append(sample)
            cloud_energy.append(sample.get_potential_energy() - zero)
    path_energy = []
    for atoms in structures:
        sample = atoms.copy()
        sample.calc = calculator
        path_energy.append(sample.get_potential_energy() - zero)
    path_energy = np.asarray(path_energy)
    cloud_energy = np.asarray(cloud_energy)

    # The endpoints are equivalent under atom permutation. Preserve the
    # labeled correspondence while aligning rotations and translations.
    samples = structures + cloud
    rmsd_r = np.asarray(calculate_rmsd_from_ref(samples, None, structures[0], 1.8))
    rmsd_p = np.asarray(calculate_rmsd_from_ref(samples, None, structures[-1], 1.8))
    band = slice(0, len(structures))
    points = slice(len(structures), None)
    basis = compute_projection_basis(rmsd_r[band], rmsd_p[band])
    progress, deviation = project_to_sd(rmsd_r, rmsd_p, basis)
    if not np.isfinite(progress).all() or np.ptp(progress[band]) < 1e-3:
        raise ValueError("the labeled endpoints do not define an RMSD valley")
    x = progress[points]
    y = deviation[points]
    padding = 0.025
    xlim = (x.min() - padding, x.max() + padding)
    ylim = (y.min() - 0.008, y.max() + 0.014)
    gradients = np.zeros(len(cloud))

    fig = plt.figure(figsize=(7.5, 6.3), layout="constrained", facecolor="white")
    grid = fig.add_gridspec(2, 1, height_ratios=(4.2, 1.3))
    ax = fig.add_subplot(grid[0])
    strip = fig.add_subplot(grid[1])
    plot_landscape_surface(
        ax,
        rmsd_r[points],
        rmsd_p[points],
        gradients,
        gradients,
        cloud_energy,
        method="rbf",
        rbf_smooth=0.002,
        cmap="viridis",
        show_pts=True,
        project_path=True,
        basis=basis,
        xlim=xlim,
        ylim=ylim,
    )
    sample_coordinates = np.column_stack((x, y))
    hull = ConvexHull(sample_coordinates)
    for collection in tuple(ax.collections):
        if isinstance(collection, ContourSet):
            if collection.filled:
                contours = collection
            else:
                collection.remove()
    contours.set_clim(cloud_energy.min(), cloud_energy.max())
    contours.set_clip_path(
        Polygon(sample_coordinates[hull.vertices], transform=ax.transData)
    )
    fig.colorbar(contours, ax=ax, label="Lennard–Jones energy above reactant (eV)")
    ax.plot(
        progress[band],
        deviation[band],
        "-o",
        color="white",
        markerfacecolor="#17354d",
        markeredgewidth=0.8,
        linewidth=2,
        markersize=5,
        zorder=45,
        label="NEB band",
    )
    saddle = int(np.argmax(path_energy[1:-1]) + 1)
    for index, label, alignment in (
        (0, "R", "left"),
        (saddle, "SP", "center"),
        (-1, "P", "right"),
    ):
        ax.annotate(
            label,
            (progress[band][index], deviation[band][index]),
            xytext=(0, 8),
            textcoords="offset points",
            ha=alignment,
            color="#192b3a",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.5},
            zorder=50,
        )
    ax.set(
        xlabel="Reaction progress in RMSD space, s (Å)",
        ylabel="Orthogonal deviation, d (Å)",
        xlim=xlim,
        ylim=ylim,
    )
    ax.legend(loc="upper right", framealpha=0.95)
    strip.set_axis_off()
    plot_structure_strip(
        strip,
        profile_strip_payload(
            structures, progress[band], path_energy, "crit_points", "energy"
        ),
        renderer="ase",
        zoom=0.38,
        rotation="15x,55y,0z",
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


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

    plot_rmsd_landscape(positions, args.output / "path-2d.png")
    print(f"{len(energies)} images, barrier {energies[saddle]:.4f} eV")


if __name__ == "__main__":
    main()
