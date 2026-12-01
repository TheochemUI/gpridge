# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "ase",
#     "chemparseplot[plot] @ git+https://github.com/HaoZeke/chemparseplot@530bd8ea3800056975a567e96bb233eb63d1a23c",
#     "h5py",
#     "jax[cpu]",
#     "numpy",
#     "polars",
#     "readcon-chemfiles>=0.23.2,<0.24",
#     "rgpycrumbs>=1.14,<2",
#     "scipy",
#     "xyzrender",
# ]
# ///
"""Plot a GPRidge band and its sampled energy landscape in RMSD coordinates."""

import argparse
from pathlib import Path

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import readcon
from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.calculators.morse import MorsePotential
from ase.geometry import find_mic
from chemparseplot.parse.projection import compute_projection_basis, project_to_sd
from chemparseplot.parse.trajectory.band_h5 import read_observations
from chemparseplot.plot.neb import (
    plot_energy_path,
    plot_landscape_surface,
    plot_structure_strip,
    profile_strip_payload,
)
from chemparseplot.plot.theme import get_theme, setup_global_theme
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator
from rgpycrumbs.geom.api.alignment import calculate_rmsd_from_ref
from xyzrender import build_config


def read_band(path):
    if path.suffix == ".con":
        frames = readcon.read_con(str(path))
        energies = np.array([frame.energy for frame in frames], dtype=float)
        structures = [frame.to_ase() for frame in frames]
    else:
        data = np.loadtxt(path, ndmin=2)
        if data.shape[1] != 16:
            raise ValueError(
                "each pentamer band row needs an energy and 15 coordinates"
            )
        energies = data[:, 0]
        structures = [Atoms("Ne5", positions=row.reshape(5, 3)) for row in data[:, 1:]]
    if len(energies) < 3 or not np.isfinite(energies).all():
        raise ValueError("use a GPRidge band with at least three stored image energies")
    return energies, structures


def evaluate_cloud(structures, system):
    if system == "lj5":
        calculator = LennardJones(epsilon=1.0, sigma=1.0, rc=15.0)
        offsets = np.r_[np.linspace(0.94, 1.0, 6), np.linspace(1.0, 1.08, 6)[1:]]
        for atoms in structures:
            atoms.pbc = False
        selection = slice(None)
    else:
        depth, r0, cutoff = 0.7102, 2.897, 9.5
        calculator = MorsePotential(
            epsilon=depth,
            rho0=1.6047 * r0,
            r0=r0,
            rcut1=(cutoff - 0.5) / r0,
            rcut2=cutoff / r0,
        )
        offsets = np.linspace(-0.22, 0.22, 9)
        displacement = np.linalg.norm(
            structures[-1].positions - structures[0].positions, axis=1
        )
        selection = displacement > 0.1
        probe_atom = int(np.argmax(displacement))

    cloud = []
    energies = []
    for atoms in structures:
        for offset in offsets:
            sample = atoms.copy()
            if system == "lj5":
                center = sample.positions.mean(axis=0)
                sample.positions = center + offset * (sample.positions - center)
            else:
                sample.positions[probe_atom, 2] += offset
            sample.calc = calculator
            cloud.append(sample)
            energies.append(sample.get_potential_energy())
    reference = structures[0].copy()
    reference.calc = calculator
    return cloud, np.asarray(energies) - reference.get_potential_energy(), selection


def recorded_cloud(path, template):
    observations = read_observations(
        str(path), atomic_numbers=template.numbers, cell=template.cell
    )
    finite = np.isfinite(observations.energies)
    cloud = []
    for positions in observations.positions[finite]:
        image = template.copy()
        image.positions = positions
        cloud.append(image)
    return cloud, observations.energies[finite], slice(None)


def plot_rmsd_landscape(
    structures, path_energy, cloud, cloud_energy, selection, output
):
    # Keep the band's atom correspondence while aligning overall rotation and translation.
    samples = [image[selection] for image in structures + cloud]
    reference = samples[0]
    for sample in samples:
        if sample.cell.rank == 3 and sample.pbc.any():
            delta = sample.positions - reference.positions
            unwrapped, _ = find_mic(delta, sample.cell, sample.pbc)
            sample.positions = reference.positions + unwrapped
        sample.pbc = False
    rmsd_r = np.asarray(calculate_rmsd_from_ref(samples, None, samples[0], 1.8))
    rmsd_p = np.asarray(
        calculate_rmsd_from_ref(samples, None, samples[len(structures) - 1], 1.8)
    )
    band = slice(0, len(structures))
    points = slice(len(structures), None)
    basis = compute_projection_basis(rmsd_r[band], rmsd_p[band])
    progress, deviation = project_to_sd(rmsd_r, rmsd_p, basis)
    if not np.isfinite(progress).all() or np.ptp(progress[band]) < 1e-3:
        raise ValueError("the labeled endpoints do not define an RMSD valley")
    x = progress[points]
    y = deviation[points]
    padding = max(np.ptp(x) * 0.04, 0.01)
    vertical_padding = max(np.ptp(y) * 0.14, 0.004)
    xlim = (x.min() - padding, x.max() + padding)
    ylim = (y.min() - vertical_padding, y.max() + vertical_padding)
    gradients = np.zeros(len(cloud))

    fig = plt.figure(figsize=(7.5, 6.3), layout="constrained", facecolor="white")
    grid = fig.add_gridspec(3, 1, height_ratios=(4.2, 1.45, 0.24), hspace=0.015)
    ax = fig.add_subplot(grid[0])
    strip = fig.add_subplot(grid[1])
    labels = fig.add_subplot(grid[2])
    labels.set_axis_off()
    plot_landscape_surface(
        ax,
        rmsd_r[points],
        rmsd_p[points],
        gradients,
        gradients,
        cloud_energy,
        method="rbf",
        rbf_smooth=0.002,
        cmap="ruhi_diverging",
        show_pts=True,
        project_path=True,
        basis=basis,
        xlim=xlim,
        ylim=ylim,
        show_variance_contours=False,
        auto_thin=True,
        max_surface_points=128,
    )
    contours = ax.collections[0]
    fig.colorbar(
        ScalarMappable(norm=contours.norm, cmap=contours.cmap),
        ax=ax,
        label="Fitted energy above reactant (eV)",
        ticks=MaxNLocator(nbins=6),
    )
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
        path_effects=[path_effects.withStroke(linewidth=3.3, foreground="#17354d")],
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
    ax.legend(loc="upper right", facecolor="white", framealpha=0.97).set_zorder(60)
    strip.set_axis_off()
    # The monatomic cluster and island show positions without inferred bonds.
    monatomic = len(np.unique(structures[0].numbers)) == 1
    structure_style = build_config("paton", hide_bonds=monatomic)
    plot_structure_strip(
        strip,
        profile_strip_payload(
            [atoms[selection] for atoms in structures],
            progress[band],
            path_energy,
            "crit_points",
            "energy",
        ),
        renderer="xyzrender",
        xyzrender_config=structure_style,
        label_ax=labels,
        show_dividers=True,
        zoom=0.38,
        rotation="15x,55y,0z",
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("band", type=Path)
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--system", choices=("lj5", "pt111", "hcn"), default="lj5")
    parser.add_argument(
        "--observations", type=Path, help="archived GPRidge band.h5 for HCN"
    )
    args = parser.parse_args()
    setup_global_theme(get_theme("ruhi"))
    try:
        energies, structures = read_band(args.band)
        if args.system == "hcn":
            if args.observations is None:
                parser.error("--system hcn needs --observations band.h5")
            for atoms in structures:
                atoms.pbc = False
            cloud, cloud_energy, selection = recorded_cloud(
                args.observations, structures[0]
            )
            cloud_energy -= energies[0]
        else:
            cloud, cloud_energy, selection = evaluate_cloud(structures, args.system)
        energies = energies - energies[0]
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    flattened = np.array([atoms.positions.ravel() for atoms in structures])
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(flattened, axis=0), axis=1))]
    saddle = int(np.argmax(energies))
    color = plt.rcParams["axes.prop_cycle"].by_key()["color"][0]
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

    plot_rmsd_landscape(
        structures,
        energies,
        cloud,
        cloud_energy,
        selection,
        args.output / "path-2d.png",
    )
    print(f"{len(energies)} images, barrier {energies[saddle]:.4f} eV")


if __name__ == "__main__":
    main()
