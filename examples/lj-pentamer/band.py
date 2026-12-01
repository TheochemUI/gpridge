# /// script
# requires-python = ">=3.11"
# dependencies = ["gpridge", "numpy"]
# ///
"""Run the LJ pentamer GP and standard bands from flat endpoint coordinates."""

import sys

import numpy as np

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
    endpoints = np.loadtxt(sys.stdin).reshape(2, 15)
    potential = PotentialWrapper.from_rgpot(forces)
    numbers = np.full(5, 10, dtype=np.int32)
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
