# /// script
# requires-python = ">=3.11"
# dependencies = ["ase", "gpridge", "numpy"]
# ///
"""Run a band with uv run --script band_examples.py standard|local|periodic."""

import argparse

import numpy as np
from ase import Atoms

from gpridge import (
    ConvergenceNorm,
    GPNEBConfig,
    LocalBandConfig,
    NEBMode,
    PeriodicBandConfig,
    atoms_config_from_ase,
    neb_search_local,
    neb_search_periodic,
    potential_muller_brown,
)
from gpridge._core import gp_neb


def bowl(x):
    return 0.5 * (x @ x), x


def standard_band():
    config = GPNEBConfig()
    config.mode = NEBMode.Standard
    config.verbose = False
    config.max_outer_iter = 400
    config.conv_tol = 0.5
    return gp_neb(
        potential_muller_brown,
        np.array([-0.558224, 1.441726]),
        np.array([0.623499, 0.028038]),
        7,
        config,
    )


def local_band():
    config = GPNEBConfig()
    config.verbose = False
    config.max_outer_iter = 2
    config.conv_tol = 1.0
    local = LocalBandConfig()
    local.initial_sweep = False
    local.inner_max = 1
    local.refit_iters = 0
    return neb_search_local(
        bowl,
        np.array([0.4, 0.0, 0.0]),
        np.array([-0.2, 0.0, 0.0]),
        1,
        config=config,
        local_config=local,
    )


def periodic_band():
    reactant = np.array([0.4, 0.0, 0.0, 0.2, 0.0, 0.0])
    product = np.array([-0.3, 0.0, 0.0, 0.2, 0.0, 0.0])
    cell = 8.0 * np.eye(3)
    atoms = Atoms("H2", positions=reactant.reshape(2, 3), cell=cell, pbc=True)
    config = PeriodicBandConfig()
    config.verbose = 0
    config.fmax = 0.05
    config.steps = 40
    config.convergence_norm = ConvergenceNorm.L2
    band = neb_search_periodic(
        bowl,
        reactant,
        product,
        3,
        box=cell,
        atoms_config=atoms_config_from_ase(atoms, frozen_indices=[1]),
        periodic_config=config,
    )
    for i in range(len(band.image_energies())):
        if not np.array_equal(band.image_positions(i)[3:], reactant[3:]):
            raise SystemExit(f"frozen atom moved on image {i}")
    return band


def main():
    routes = {"standard": standard_band, "local": local_band, "periodic": periodic_band}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=routes)
    args = parser.parse_args()
    band = routes[args.mode]()
    for i, energy in enumerate(band.image_energies()):
        print(f"image {i}  E = {energy:9.4f}")
    print(
        f"converged {int(band.converged)} oracle {band.oracle_calls} "
        f"certificate {band.n_certificate_calls} barrier {band.barrier_energy:.4f}"
    )


if __name__ == "__main__":
    main()
