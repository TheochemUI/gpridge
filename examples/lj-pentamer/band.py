# /// script
# requires-python = ">=3.11"
# dependencies = ["ase", "gpridge", "numpy", "readcon-chemfiles>=0.23.2,<0.24"]
# ///
"""Run the LJ pentamer GP and standard bands from two CON files."""

import argparse

import numpy as np
import readcon

from gpridge import (
    GPNEBConfig,
    NEBMode,
    PotentialWrapper,
    neb_search_potential,
    potential_lj,
)


def forces(positions, atomic_numbers, cell):
    energy, gradient = potential_lj(positions.ravel(), len(atomic_numbers))
    return energy, -gradient.reshape(positions.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reactant")
    parser.add_argument("product")
    args = parser.parse_args()
    reactant = readcon.read_first_frame(args.reactant).to_ase()
    product = readcon.read_first_frame(args.product).to_ase()
    numbers = reactant.numbers.astype(np.int32)
    if len(numbers) != 5 or not np.array_equal(numbers, product.numbers):
        parser.error("use the supplied five-atom endpoints with matching atom order")
    endpoints = reactant.positions.ravel(), product.positions.ravel()
    potential = PotentialWrapper.from_rgpot(forces)
    # The search is isolated, regardless of the storage cell in the CON files.
    cell = np.zeros((3, 3))
    calls = {}
    for name, mode, iterations in (
        ("standard", NEBMode.Standard, 2000),
        ("gp", NEBMode.GP_OIE, 200),
    ):
        config = GPNEBConfig()
        config.mode = mode
        config.conv_tol = 0.05
        config.max_outer_iter = iterations
        config.verbose = False
        band = neb_search_potential(potential, numbers, cell, *endpoints, 7, config)
        energies = band.image_energies()
        positions = np.stack([band.image_positions(i) for i in range(len(energies))])
        barrier = band.barrier_energy
        if not band.converged or len(energies) != 9 or abs(barrier - 0.6232) > 0.001:
            raise SystemExit(f"{name}: unexpected band or barrier {barrier:.6f} eV")
        np.savetxt(f"{name}.dat", np.column_stack((energies, positions)))
        calls[name] = band.oracle_calls
        print(f"{name}: barrier {barrier:.4f} eV, {band.oracle_calls} oracle calls")

    if calls["gp"] >= calls["standard"]:
        raise SystemExit("GP band did not reduce oracle calls")


if __name__ == "__main__":
    main()
