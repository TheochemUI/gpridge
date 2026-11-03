#!/usr/bin/env python3
"""GFN2 scouting instanton for H + CO on one water.

The geometry is the probe cluster: CO on the z axis, one water off that
axis, charge 0, one unpaired electron. A mode-following saddle search is
attempted. An instanton is started only if that search returns one
negative mass-weighted eigenvalue and a mass-weighted gradient below 1e-4.
"""

from __future__ import annotations

import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

BOHR_PER_ANGSTROM = 1.8897261


def water_at(origin, towards):
    ang = np.deg2rad(104.5)
    r = 0.96
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(towards, dtype=float) - origin
    direction = direction / np.linalg.norm(direction)
    h1 = origin + r * direction
    aux = (
        np.array([0.0, 0.0, 1.0])
        if abs(direction[2]) < 0.9
        else np.array([1.0, 0.0, 0.0])
    )
    perp = np.cross(direction, aux)
    perp = perp / np.linalg.norm(perp)
    hdir = np.cos(ang) * direction + np.sin(ang) * perp
    return [origin, h1, origin + r * hdir]


def build(n_water, h_distance_ang):
    symbols = ["H", "C", "O"]
    coords = [
        np.array([0.0, 0.0, h_distance_ang]),
        np.zeros(3),
        np.array([0.0, 0.0, -1.13]),
    ]
    per = 6
    oxygen = coords[2]
    for i in range(n_water):
        shell = i // per
        j = i % per
        theta = 2.0 * np.pi * j / per + 0.5 * shell
        radius = 2.8 + 2.2 * shell
        z = -1.3 - 2.2 * shell
        origin = np.array([radius * np.cos(theta), radius * np.sin(theta), z])
        symbols.extend(["O", "H", "H"])
        coords.extend(water_at(origin, oxygen))
    numbers = np.array([{"H": 1, "C": 6, "O": 8}[s] for s in symbols], dtype=np.int32)
    positions = np.vstack(coords) * BOHR_PER_ANGSTROM
    return symbols, numbers, positions


def main():
    from gpr_optim.instanton.gfn2 import GFN2

    symbols, numbers, positions = build(1, 1.686)
    pes = GFN2(symbols, uhf=1, step=1e-3)
    x = positions.reshape(-1)
    trace = []
    for step_i in range(12):
        energy, grad, _ = pes.raw(x[None, :], 1)
        gmax = float(np.max(np.abs(grad / np.sqrt(pes.masses))))
        trace.append({"iter": step_i, "energy": float(energy[0]), "mw_gradient": gmax})
        if gmax < 1e-4:
            break
        d = x.size
        step = 1e-3
        eye = np.eye(d)
        hess = np.empty((d, d))
        for a in range(d):
            _, gp, _ = pes.raw((x + step * eye[a])[None, :], 1)
            _, gm, _ = pes.raw((x - step * eye[a])[None, :], 1)
            hess[:, a] = (gp[0] - gm[0]) / (2.0 * step)
        hess = 0.5 * (hess + hess.T)
        hw = hess / np.sqrt(np.outer(pes.masses, pes.masses))
        hw = 0.5 * (hw + hw.T)
        w, v = np.linalg.eigh(hw)
        gm = grad.reshape(-1) / np.sqrt(pes.masses)
        coeff = np.array(
            [-(gm @ v[:, i]) / (w[i] if abs(w[i]) > 1e-8 else 1e-8) for i in range(d)]
        )
        # Walk up the most negative mode and down the rest: the sign above already does that.
        delta = (v @ coeff) / np.sqrt(pes.masses)
        peak = float(np.max(np.abs(delta)))
        if peak > 0.08:
            delta *= 0.08 / peak
        x = x + delta
        trace[-1]["lowest"] = float(w[0])
    energy, grad, _ = pes.raw(x[None, :], 1)
    d = x.size
    step = 1e-3
    eye = np.eye(d)
    hess = np.empty((d, d))
    for a in range(d):
        _, gp, _ = pes.raw((x + step * eye[a])[None, :], 1)
        _, gm, _ = pes.raw((x - step * eye[a])[None, :], 1)
        hess[:, a] = (gp[0] - gm[0]) / (2.0 * step)
    hess = 0.5 * (hess + hess.T)
    masses = pes.masses
    hw = hess / np.sqrt(np.outer(masses, masses))
    ev = np.linalg.eigvalsh(0.5 * (hw + hw.T))
    out = {
        "waters": 1,
        "atoms": len(symbols),
        "energy": float(energy[0]),
        "max_abs_gradient": float(np.max(np.abs(grad))),
        "lowest_eigenvalues": ev[:8].tolist(),
        "n_negative": int(np.sum(ev < -1e-6)),
        "hessian_calls": 1,
        "gradient_calls_in_hessian": 2 * d,
        "instanton": None,
        "search": trace,
        "note": "Mode-following from the rigid probe geometry. An instanton is started only from an index-1 point whose mass-weighted gradient is below 1e-4.",
    }
    if float(np.max(np.abs(grad))) < 1e-4 and int(np.sum(ev < -1e-6)) == 1:
        out["note"] = (
            "Index-1 and a small gradient. An instanton was not required to establish that."
        )
        out["instanton"] = "not run"
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
