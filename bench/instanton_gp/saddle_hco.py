#!/usr/bin/env python3
"""Index-1 saddle of H + CO (+ waters) on GFN2 with Sella.

The incoming H starts 1.9 Angstrom from C. CO lies on the z axis at 1.13 Angstrom.
Waters, when requested, sit off that axis. Sella is a restricted-step saddle
search (P-RFO like) and keeps its own Hessian. The run stops at a maximum
force of 0.02 eV/Angstrom or after a step cap.
"""

from __future__ import annotations

import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from ase import Atoms
from ase.vibrations import Vibrations
from sella import Sella
from tblite.ase import TBLite

BOHR = 0.529177210903
EV = 27.211386245988


def build(n_water, h_distance=1.7):
    symbols = ["H", "C", "O"]
    # Off-axis approach so a linear second-order point is not the start.
    angle = np.deg2rad(25.0)
    coords = [
        np.array([h_distance * np.sin(angle), 0.0, h_distance * np.cos(angle)]),
        np.zeros(3),
        np.array([0.0, 0.0, -1.13]),
    ]
    oxygen = coords[2]
    for i in range(n_water):
        theta = 2.0 * np.pi * i / 6.0 + 0.4 * (i // 6)
        shell = i // 6
        radius = 2.8 + 2.2 * shell
        z = -1.3 - 2.2 * shell
        origin = np.array([radius * np.cos(theta), radius * np.sin(theta), z])
        direction = oxygen - origin
        direction = direction / np.linalg.norm(direction)
        ang = np.deg2rad(104.5)
        bond = 0.96
        h1 = origin + bond * direction
        aux = (
            np.array([1.0, 0.0, 0.0])
            if abs(direction[0]) < 0.9
            else np.array([0.0, 0.0, 1.0])
        )
        perp = np.cross(direction, aux)
        perp = perp / np.linalg.norm(perp)
        hdir = np.cos(ang) * direction + np.sin(ang) * perp
        symbols.extend(["O", "H", "H"])
        coords.extend([origin, h1, origin + bond * hdir])
    return Atoms(symbols, positions=np.vstack(coords))


def prfo(atoms, steps=20, cap=0.08):
    """Partitioned RFO in Cartesian Angstrom, energies in eV.

    The lowest eigenpair is maximized and the rest are minimized.
    """
    hist = []
    x = atoms.positions.reshape(-1).copy()
    dim = x.size
    for it in range(steps):
        atoms.positions = x.reshape(-1, 3)
        energy = float(atoms.get_potential_energy())
        grad = -atoms.get_forces().reshape(-1)
        gmax = float(np.max(np.abs(grad)))
        hess = np.empty((dim, dim))
        delta = 1e-3
        for a in range(dim):
            xp = x.copy()
            xm = x.copy()
            xp[a] += delta
            xm[a] -= delta
            atoms.positions = xp.reshape(-1, 3)
            gp = -atoms.get_forces().reshape(-1)
            atoms.positions = xm.reshape(-1, 3)
            gm = -atoms.get_forces().reshape(-1)
            hess[:, a] = (gp - gm) / (2.0 * delta)
        hess = 0.5 * (hess + hess.T)
        evals, evecs = np.linalg.eigh(hess)
        gv = evecs.T @ grad
        # RFO shift on the lowest mode: solve the 2x2.
        lam = float(evals[0])
        g0 = float(gv[0])
        # (lam, g0; g0, 0) eigenvector with the larger |step| root.
        disc = lam * lam + 4.0 * g0 * g0
        root = 0.5 * (lam + np.sign(lam if lam != 0 else 1.0) * np.sqrt(disc))
        if abs(root) < 1e-12:
            root = 1e-12
        coeff = np.zeros(dim)
        coeff[0] = -g0 / root
        for i in range(1, dim):
            shift = float(evals[i]) if abs(evals[i]) > 1e-8 else 1e-8
            coeff[i] = -float(gv[i]) / shift
        step = evecs @ coeff
        peak = float(np.max(np.abs(step)))
        if peak > cap:
            step *= cap / peak
        x = x + step
        hc = float(np.linalg.norm(x.reshape(-1, 3)[0] - x.reshape(-1, 3)[1]))
        hist.append(
            {
                "iter": it,
                "energy_ev": energy,
                "gmax": gmax,
                "lowest": float(evals[0]),
                "n_negative": int(np.sum(evals < -1e-3)),
                "h_c_distance_A": hc,
            }
        )
        if gmax < 0.02 and int(np.sum(evals < -1e-3)) == 1:
            break
    atoms.positions = x.reshape(-1, 3)
    return hist


def neb_highest(n_water):
    """Climbing-image NEB from separated H+CO to a short H–C contact."""
    from ase.mep import NEB
    from ase.optimize import FIRE

    reactant = build(n_water, h_distance=3.0)
    product = build(n_water, h_distance=1.15)
    images = [reactant]
    for _ in range(5):
        images.append(reactant.copy())
    images.append(product)
    for image in images:
        image.calc = TBLite(method="GFN2-xTB", charge=0, uhf=1, verbosity=0)
    band = NEB(images, climb=False)
    band.interpolate(method="idpp")
    FIRE(band, logfile=None).run(fmax=0.1, steps=40)
    band = NEB(images, climb=True)
    FIRE(band, logfile=None).run(fmax=0.05, steps=40)
    energies = [float(image.get_potential_energy()) for image in images]
    top = int(np.argmax(energies))
    return images[top], energies, top


def main():
    n_water = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    atoms, neb_energies, top = neb_highest(n_water)
    start_e = neb_energies[0]
    hist = prfo(atoms, steps=min(steps, 12), cap=0.05)
    last = hist[-1]
    opt_steps = 0
    converged = bool(last["n_negative"] == 1 and last["gmax"] < 0.05)
    if not converged:
        opt = Sella(atoms, order=1, logfile=None, trajectory=None)
        opt.run(fmax=0.02, steps=steps)
        opt_steps = int(opt.nsteps)
        converged = bool(opt.converged())
    energy = float(atoms.get_potential_energy())
    forces = atoms.get_forces()
    fmax = float(np.max(np.linalg.norm(forces, axis=1)))
    # One numerical vibration at the end. Sella's internal Hessian is not the report.
    vib = Vibrations(atoms, delta=0.01, nfree=2)
    vib.run()
    raw = np.asarray(vib.get_frequencies())
    vib.clean()
    # Imaginary modes come back as negative imaginary numbers, or as negative reals.
    signed = []
    for value in raw:
        value = complex(value)
        signed.append(
            float(-abs(value.imag) if abs(value.imag) > abs(value.real) else value.real)
        )
    n_imag = int(np.sum(np.array(signed) < -20.0))
    out = {
        "n_water": n_water,
        "n_atoms": len(atoms),
        "neb_energies_ev": neb_energies,
        "neb_top_image": top,
        "reactant_energy_ev": start_e,
        "steps_requested": steps,
        "prfo": hist,
        "sella_steps": opt_steps,
        "converged": converged,
        "energy_ev": energy,
        "barrier_ev_from_start": energy - start_e,
        "fmax_ev_A": fmax,
        "frequencies_cm": signed,
        "n_below_minus_20": n_imag,
        "positions": atoms.positions.tolist(),
        "symbols": atoms.get_chemical_symbols(),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
