#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Monotone IRC on the analytical surfaces the unit tests already use.

The withdrawn success judge kicked 0.01 along a mode and ran LBFGS with
no line search. This script does not use that judge. From an index-1
point it steps along the lowest Hessian mode, then minimises with a
backtracking line search that refuses a step whose energy rises. A
second walker takes the same kick and a full LBFGS step with no line
search, and reports whether that energy rose.

Muller-Brown and LEPS are the cheap potentials in
gpr/potentials/AnalyticalPotentials.h. They are not the float32 UMA
ledger, and the numbers printed here are not paper numbers.
"""

from __future__ import annotations

import math
import time

import numpy as np


def muller_brown(xy: np.ndarray) -> tuple[float, np.ndarray]:
    a = np.array([-200.0, -100.0, -170.0, 15.0])
    aa = np.array([-1.0, -1.0, -6.5, 0.7])
    b = np.array([0.0, 0.0, 11.0, 0.6])
    cc = np.array([-10.0, -10.0, -6.5, 0.7])
    x0 = np.array([1.0, 0.0, -0.5, -1.0])
    y0 = np.array([0.0, 0.5, 1.5, 1.0])
    x, y = float(xy[0]), float(xy[1])
    dx = x - x0
    dy = y - y0
    exponent = np.clip(aa * dx * dx + b * dx * dy + cc * dy * dy, -80.0, 80.0)
    term = a * np.exp(exponent)
    energy = float(np.sum(term))
    dedx = float(np.sum(term * (2.0 * aa * dx + b * dy)))
    dedy = float(np.sum(term * (b * dx + 2.0 * cc * dy)))
    return energy, np.array([dedx, dedy], dtype=float)


def leps(r: np.ndarray) -> tuple[float, np.ndarray]:
    """Collinear LEPS. Same constants as AnalyticalPotentials.h."""
    alpha = 1.942
    r_e = 0.742
    d_ab, d_bc, d_ac = 4.746, 4.746, 3.445
    s_ab, s_bc, s_ac = 0.05, 0.30, 0.05

    def qj(rr: float, depth: float) -> tuple[float, float, float, float]:
        v = alpha * (rr - r_e)
        ev = math.exp(-v)
        e2v = math.exp(-2.0 * v)
        q = 0.5 * depth * (1.5 * e2v - ev)
        dq = 0.5 * depth * alpha * (-3.0 * e2v + ev)
        j = 0.25 * depth * (e2v - 6.0 * ev)
        dj = 0.25 * depth * alpha * (-2.0 * e2v + 6.0 * ev)
        return q, dq, j, dj

    r_ab = float(r[0])
    r_bc = float(r[1])
    r_ac = r_ab + r_bc
    q_ab, dq_ab, j_ab, dj_ab = qj(r_ab, d_ab)
    q_bc, dq_bc, j_bc, dj_bc = qj(r_bc, d_bc)
    q_ac, dq_ac, j_ac, dj_ac = qj(r_ac, d_ac)
    op_ab = 1.0 / (1.0 + s_ab)
    op_bc = 1.0 / (1.0 + s_bc)
    op_ac = 1.0 / (1.0 + s_ac)
    qs = q_ab * op_ab + q_bc * op_bc + q_ac * op_ac
    j_ab_s = j_ab * op_ab
    j_bc_s = j_bc * op_bc
    j_ac_s = j_ac * op_ac
    js = (
        j_ab_s * j_ab_s
        + j_bc_s * j_bc_s
        + j_ac_s * j_ac_s
        - j_ab_s * j_bc_s
        - j_bc_s * j_ac_s
        - j_ab_s * j_ac_s
    )
    sqrt_j = math.sqrt(max(js, 1.0e-30))
    energy = qs - sqrt_j
    dj_ab_s = dj_ab * op_ab
    dj_bc_s = dj_bc * op_bc
    dj_ac_s = dj_ac * op_ac
    djs_d_ab = dj_ab_s * (2.0 * j_ab_s - j_bc_s - j_ac_s)
    djs_d_bc = dj_bc_s * (2.0 * j_bc_s - j_ab_s - j_ac_s)
    djs_d_ac = dj_ac_s * (2.0 * j_ac_s - j_bc_s - j_ab_s)
    de_d_ab = dq_ab * op_ab - 0.5 / sqrt_j * djs_d_ab
    de_d_bc = dq_bc * op_bc - 0.5 / sqrt_j * djs_d_bc
    de_d_ac = dq_ac * op_ac - 0.5 / sqrt_j * djs_d_ac
    return energy, np.array([de_d_ab + de_d_ac, de_d_bc + de_d_ac])


def hessian(fn, x: np.ndarray, eps: float = 1.0e-5) -> np.ndarray:
    n = x.size
    h = np.zeros((n, n))
    for i in range(n):
        step = np.zeros(n)
        step[i] = eps
        _, gp = fn(x + step)
        _, gm = fn(x - step)
        h[:, i] = (gp - gm) / (2.0 * eps)
    return 0.5 * (h + h.T)


def lowest_mode(fn, x: np.ndarray) -> tuple[float, np.ndarray]:
    vals, vecs = np.linalg.eigh(hessian(fn, x))
    mode = vecs[:, 0]
    mode = mode / np.linalg.norm(mode)
    return float(vals[0]), mode


def armijo_descent(fn, x: np.ndarray, force_tol: float, max_steps: int) -> dict:
    """Steepest descent. Every accepted step lowers the energy."""
    x = np.array(x, dtype=float)
    energy, grad = fn(x)
    calls = 1
    rose = False
    for _ in range(max_steps):
        force = float(np.linalg.norm(grad))
        if force < force_tol:
            break
        # Unit downhill direction. The trial length is a displacement,
        # capped, so a steep well cannot propose a step of many angstroms.
        direction = -grad / force
        slope = float(np.dot(grad, direction))
        step = 0.2
        accepted = False
        for _trial in range(40):
            trial = x + step * direction
            trial_energy, trial_grad = fn(trial)
            calls += 1
            # An uphill trial is recorded even though it is not accepted.
            # The old check sat inside the accept branch, where the energy
            # has already fallen, so the flag could not become true.
            if trial_energy > energy + 1.0e-12:
                rose = True
            if trial_energy <= energy + 1.0e-4 * step * slope:
                x = trial
                energy = trial_energy
                grad = trial_grad
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
    return {
        "x": x,
        "energy": energy,
        "force": float(np.linalg.norm(grad)),
        "calls": calls,
        "energy_rose": rose,
    }


def lbfgs_no_linesearch(fn, x: np.ndarray, steps: int) -> dict:
    """Simplified model of a no-line-search walker.

    The withdrawn judge kicked 0.01 and ran LBFGS with no line search.
    This function is not that implementation. It is a two-loop LBFGS
    that takes a unit step and does not backtrack. The log labels it
    `simplified-unit-step-lbfgs`.
    """
    x = np.array(x, dtype=float)
    energy, grad = fn(x)
    calls = 1
    rose = False
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    for _ in range(steps):
        q = grad.copy()
        alphas = []
        rhos = []
        for s, y in zip(reversed(s_hist), reversed(y_hist)):
            rho = 1.0 / float(np.dot(y, s))
            alpha = rho * float(np.dot(s, q))
            q = q - alpha * y
            alphas.append(alpha)
            rhos.append(rho)
        gamma = 1.0
        if s_hist:
            gamma = float(np.dot(s_hist[-1], y_hist[-1]) / np.dot(y_hist[-1], y_hist[-1]))
        direction = gamma * q
        for s, y, alpha, rho in zip(s_hist, y_hist, reversed(alphas), reversed(rhos)):
            beta = rho * float(np.dot(y, direction))
            direction = direction + s * (alpha - beta)
        # Descent direction is minus the inverse-Hessian application.
        direction = -direction
        trial = x + direction
        trial_energy, trial_grad = fn(trial)
        calls += 1
        if trial_energy > energy + 1.0e-12:
            rose = True
        s_vec = trial - x
        y_vec = trial_grad - grad
        if float(np.dot(y_vec, s_vec)) > 1.0e-16:
            s_hist.append(s_vec)
            y_hist.append(y_vec)
            if len(s_hist) > 8:
                s_hist.pop(0)
                y_hist.pop(0)
        x = trial
        energy = trial_energy
        grad = trial_grad
        if float(np.linalg.norm(grad)) < 1.0e-6:
            break
    return {
        "x": x,
        "energy": energy,
        "force": float(np.linalg.norm(grad)),
        "calls": calls,
        "energy_rose": rose,
    }


def nearest(point: np.ndarray, targets: list[tuple[str, np.ndarray]]) -> tuple[str, float]:
    best_name = ""
    best = 1.0e99
    for name, target in targets:
        dist = float(np.linalg.norm(point - target))
        if dist < best:
            best = dist
            best_name = name
    return best_name, best


def polish_stationary(fn, x: np.ndarray, steps: int = 25) -> np.ndarray:
    """Newton on the gradient, damped if the force does not fall."""
    x = np.array(x, dtype=float)
    for _ in range(steps):
        _, grad = fn(x)
        force = float(np.linalg.norm(grad))
        if force < 1.0e-8:
            break
        delta = np.linalg.solve(hessian(fn, x), grad)
        step = 1.0
        improved = False
        for _trial in range(20):
            trial = x - step * delta
            _, trial_grad = fn(trial)
            if float(np.linalg.norm(trial_grad)) < force:
                x = trial
                improved = True
                break
            step *= 0.5
        if not improved:
            break
    return x


def follow_saddle(name: str, fn, saddle: np.ndarray, minima: list[tuple[str, np.ndarray]]) -> None:
    t0 = time.perf_counter()
    saddle = polish_stationary(fn, saddle)
    curvature, mode = lowest_mode(fn, saddle)
    energy, grad = fn(saddle)
    print(f"surface {name}")
    print(f"  saddle_energy={energy:.8f} saddle_force={np.linalg.norm(grad):.3e} curvature={curvature:.6f}")
    ends = []
    calls = 2
    for sign in (+1.0, -1.0):
        kick = saddle + sign * 0.01 * mode
        mono = armijo_descent(fn, kick, force_tol=1.0e-4, max_steps=2000)
        bare = lbfgs_no_linesearch(fn, kick, steps=30)
        where, dist = nearest(mono["x"], minima)
        arrived = mono["force"] < 1.0e-3 and dist < 0.05
        ends.append(where if arrived else "unsettled")
        calls += mono["calls"] + bare["calls"]
        print(
            f"  sign {sign:+.0f} monotone_force={mono['force']:.3e} "
            f"monotone_rose={mono['energy_rose']} minimum={where} rmsd={dist:.4e} "
            f"arrived={int(arrived)} "
            f"noline_walker=simplified-unit-step-lbfgs "
            f"noline_rose={bare['energy_rose']} noline_energy={bare['energy']:.6f} "
            f"kick_energy={fn(kick)[0]:.6f} "
            f"x={mono['x'][0]:.6f},{mono['x'][1]:.6f}"
        )
    wall = time.perf_counter() - t0
    connected = ends[0] != ends[1] and "unsettled" not in ends
    print(f"  sides={ends[0]},{ends[1]} connected={int(connected)} calls={calls} wall_s={wall:.6f}")


def main() -> None:
    mb_minima = [
        ("min_a", np.array([-0.558224, 1.441726])),
        ("min_b", np.array([0.623499, 0.028038])),
        ("min_c", np.array([-0.050011, 0.466694])),
    ]
    mb_saddles = [
        np.array([-0.822002, 0.624313]),
        np.array([0.212487, 0.292988]),
    ]
    print("potential analytical-muller-brown")
    print("note not a UMA ledger number")
    for i, saddle in enumerate(mb_saddles):
        follow_saddle(f"muller-brown-saddle-{i}", muller_brown, saddle, mb_minima)
    print("potential analytical-leps")
    print("note not a UMA ledger number")
    follow_saddle(
        "leps-saddle",
        leps,
        np.array([0.929, 0.929]),
        [("reactant", np.array([0.742, 4.0])), ("product", np.array([4.0, 0.742]))],
    )


if __name__ == "__main__":
    main()
