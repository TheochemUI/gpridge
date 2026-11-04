# SPDX-License-Identifier: MIT
"""Outer loop around a spectral Newton solve on the GP surface.

Each pass converges the surrogate, then scores the true Galerkin residual
from fresh energies and gradients at the quadrature beads. Those values
retrain the GP. A line-search rejection on the surrogate is another
training pass, not a converged orbit. The loop stops when the true
residual is below the same tolerance as the uncoupled Newton.
"""

from __future__ import annotations

import numpy as np

from .spectral.cc_galerkin import cosine_at, galerkin_cc, newton_cc, rigid_generators_cc
from .spectral.spectral import CallCounter


def projected_residual(coeff, beta, masses, pes, quad_m):
    """Mass-weighted max norm of the rigid-projected Galerkin residual."""
    residual, _, _, _ = galerkin_cc(
        coeff, beta, masses, pes, CallCounter(), False, quad_m
    )
    q = rigid_generators_cc(coeff, beta, masses, quad_m)
    rr = residual.reshape(-1)
    if q.shape[1]:
        rr = rr - q @ (q.T @ rr)
    sqrt_m = np.sqrt(masses)
    return float(np.max(np.abs(rr.reshape(coeff.shape) / sqrt_m)))


def _true_pes(raw):
    def pes(x, deriv):
        energy, grad, _ = raw(x, 0 if deriv < 1 else 1)
        return energy, grad, None

    return pes


def _nodes(coeff, beta, quad_m):
    from .spectral.cc_galerkin import cc_grid

    theta, _, _ = cc_grid(quad_m, beta)
    return cosine_at(coeff, theta)


def enrich(gate, nodes, hessian, n_dir=4, eps=0.03):
    """Orbit beads plus force differences at the turning points.

    The turning points are the ends of the half-period grid. Displacements
    are along the softest mass-weighted eigenvectors of ``hessian``. Both
    sides of each displacement are gradient observations, which is the
    force-difference information for those directions. One refit at the end.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    hessian = np.asarray(hessian, dtype=np.float64)
    sm = gate.sqrt_m
    hw = hessian / (sm[:, None] * sm[None, :])
    hw = 0.5 * (hw + hw.T)
    _evals, vecs = np.linalg.eigh(hw)
    n_dir = int(min(n_dir, vecs.shape[1]))
    turns = np.vstack([nodes[0], nodes[-1]])
    cloud = [nodes]
    for point in turns:
        for k in range(n_dir):
            cart = vecs[:, k] / sm
            norm = float(np.linalg.norm(cart))
            if norm == 0.0:
                continue
            cart /= norm
            cloud.append((point + eps * cart)[None, :])
            cloud.append((point - eps * cart)[None, :])
    batch = np.vstack(cloud)
    _energy, _grad, added = gate.collect_true(batch)
    gate._fit()
    return int(added), int(batch.shape[0])


def hessian_panel(gate, nodes):
    """Relative Frobenius error at the turning points and two interior beads.

    The analytic posterior Hessian is left as it is. This only compares it
    with a fresh finite-difference Hessian.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    n = nodes.shape[0]
    pick = [0, n // 4, n // 2, n - 1]
    pick = list(dict.fromkeys(int(i) for i in pick))
    stats, _true_h, _gp_h = gate.hessian_check(nodes[pick])
    stats["indices"] = pick
    return stats


def retrain_loop(
    coeff,
    beta,
    masses,
    gate,
    raw,
    h_ref,
    tol,
    quad_m,
    max_inner=4,
    max_outer=6,
    cap=0.2,
    b_floor=None,
):
    """GP Newton, true residual, enrich, retrain. Hessian error each pass."""
    from .spectral.spectral import kinetic_integrals

    coeff = np.array(coeff, dtype=np.float64, copy=True)
    _kinetic, b_now = kinetic_integrals(coeff, beta, masses)
    if b_floor is None:
        b_floor = 0.4 * b_now
    records = []
    true_res = None
    # The first surrogate needs the orbit and the turning-point force differences.
    enrich(gate, _nodes(coeff, beta, quad_m), h_ref)
    for outer in range(int(max_outer)):
        before = gate.as_dict()
        coeff, hist = newton_cc(
            coeff,
            beta,
            masses,
            gate.mean_pes,
            CallCounter(),
            tol,
            int(max_inner),
            cap,
            quad_m,
            b_floor,
        )
        rejected = any(row.get("line_search") == "rejected" for row in hist)
        gp_res = float(hist[-1]["residual"])
        nodes = _nodes(coeff, beta, quad_m)
        true_res = projected_residual(coeff, beta, masses, _true_pes(raw), quad_m)
        n_nodes = int(nodes.shape[0])
        gate.energy += n_nodes
        gate.gradient += n_nodes
        added, queried = enrich(gate, nodes, h_ref)
        _kinetic, b_int = kinetic_integrals(coeff, beta, masses)
        panel = hessian_panel(gate, nodes)
        after = gate.as_dict()
        records.append(
            {
                "outer": outer,
                "rejected": bool(rejected),
                "added": int(added),
                "queried": int(queried),
                "gp_residual": gp_res,
                "true_residual": true_res,
                "b_int": float(b_int),
                "hessian_error": panel,
                "calls": {
                    "gradient": after["gradient"] - before["gradient"],
                    "hessian": after["hessian"] - before["hessian"],
                    "displaced_gradients": after["displaced_gradients"]
                    - before["displaced_gradients"],
                    "gradient_evaluations": (
                        after["gradient"] + after["displaced_gradients"]
                    )
                    - (before["gradient"] + before["displaced_gradients"]),
                },
            }
        )
        if true_res < tol and not rejected and b_int >= b_floor:
            break
        worse = records[-2]["true_residual"] if len(records) > 1 else true_res + 1.0
        if (rejected or true_res > 0.9 * worse) and true_res >= tol:
            coeff = _true_descent(
                coeff, beta, masses, raw, gate, quad_m, cap, true_res, b_floor
            )
            records[-1]["descended"] = True
            records[-1]["true_residual_after_descent"] = projected_residual(
                coeff, beta, masses, _true_pes(raw), quad_m
            )
    return coeff, records, true_res


def outer_newton(
    coeff,
    beta,
    masses,
    gate,
    raw,
    tol,
    quad_m,
    max_inner=6,
    max_outer=8,
    cap=0.15,
    b_floor=0.0,
):
    """Return coefficients, per-outer records, and the final true residual."""
    coeff = np.array(coeff, dtype=np.float64, copy=True)
    records = []
    true_res = None
    previous = None
    for outer in range(int(max_outer)):
        before = gate.as_dict()
        if gate.model.n == 0 or not gate.model._ready:
            gate.observe_true(_nodes(coeff, beta, quad_m))
        coeff, hist = newton_cc(
            coeff,
            beta,
            masses,
            gate.mean_pes,
            CallCounter(),
            tol,
            int(max_inner),
            cap,
            quad_m,
            b_floor,
        )
        rejected = any(row.get("line_search") == "rejected" for row in hist)
        gp_res = float(hist[-1]["residual"])
        x = _nodes(coeff, beta, quad_m)
        _energy, _grad, added = gate.observe_true(x)
        true_res = projected_residual(coeff, beta, masses, _true_pes(raw), quad_m)
        n_nodes = int(x.shape[0])
        gate.energy += n_nodes
        gate.gradient += n_nodes
        gate.true_batches += 1
        descended = False
        # Rejection freezes the coefficients, so the same beads would be
        # appended again and the surrogate would not change. A true steepest
        # step moves the orbit before the next pass. The same step is used
        # when a surrogate move increases the true residual.
        need_descent = rejected or (previous is not None and true_res > previous)
        if need_descent and true_res >= tol:
            coeff = _true_descent(
                coeff, beta, masses, raw, gate, quad_m, cap, true_res, b_floor
            )
            x = _nodes(coeff, beta, quad_m)
            gate.observe_true(x)
            true_res = projected_residual(coeff, beta, masses, _true_pes(raw), quad_m)
            n_nodes = int(x.shape[0])
            gate.energy += n_nodes
            gate.gradient += n_nodes
            descended = True
        after = gate.as_dict()
        records.append(
            {
                "outer": outer,
                "rejected": bool(rejected),
                "descended": descended,
                "gp_residual": gp_res,
                "true_residual": true_res,
                "added": int(added),
                "inner": [
                    {
                        "iter": row.get("iter"),
                        "residual": row.get("residual"),
                        "line_search": row.get("line_search"),
                        "lam": row.get("lam"),
                        "accepted_residual": row.get("accepted_residual"),
                    }
                    for row in hist
                ],
                "calls": {
                    "gradient": after["gradient"] - before["gradient"],
                    "energy": after["energy"] - before["energy"],
                    "hessian": after["hessian"] - before["hessian"],
                    "displaced_gradients": after["displaced_gradients"]
                    - before["displaced_gradients"],
                },
            }
        )
        previous = true_res
        if true_res < tol and not rejected:
            break
    return coeff, records, true_res


def _b_ok(trial, beta, masses, b_floor, b_now=None):
    from .spectral.spectral import kinetic_integrals

    _k, b_int = kinetic_integrals(trial, beta, masses)
    if b_floor > 0.0 and b_int < b_floor:
        return False
    if b_now is not None and b_now > 1e-4 and b_int < 0.25 * b_now:
        return False
    return True


def _inexact_true_step(coeff, beta, masses, gate, raw, quad_m, cap, base, b_floor=0.0):
    """One damped Newton step: GP Jacobian, true residual, true line search.

    At most a handful of gradient batches. No true Hessian.
    """
    from .spectral.cc_galerkin import _bordered_step

    counted = {"n": 0}

    def pes(x, deriv):
        if deriv >= 2:
            _e, _g, hess = gate.mean_pes(x, 2)
            energy, grad, _ = raw(x, 1)
        else:
            energy, grad, _ = raw(x, 1 if deriv >= 1 else 0)
            hess = None
        counted["n"] += int(len(energy))
        gate.energy += int(len(energy))
        if deriv >= 1:
            gate.gradient += int(len(energy))
            gate.true_batches += 1
        return energy, grad, hess

    residual, jac, _, _ = galerkin_cc(
        coeff, beta, masses, pes, CallCounter(), True, quad_m
    )
    q = rigid_generators_cc(coeff, beta, masses, quad_m)
    rr = residual.reshape(-1)
    if q.shape[1]:
        rr = rr - q @ (q.T @ rr)
    from .spectral.spectral import kinetic_integrals

    _k, b_now = kinetic_integrals(coeff, beta, masses)
    scale_j = max(float(np.max(np.abs(jac))), 1.0)
    best_coeff = coeff
    best = base
    for lam in (0.0, 1e-4 * scale_j, 1e-2 * scale_j, scale_j):
        step = _bordered_step(jac, rr, q, lam).reshape(coeff.shape)
        peak = float(np.max(np.abs(step))) if step.size else 0.0
        if peak > cap:
            step = step * (cap / peak)
        scale = 1.0
        for _ in range(4):
            trial = coeff + scale * step
            if not _b_ok(trial, beta, masses, b_floor, b_now):
                scale *= 0.5
                continue
            got = projected_residual(trial, beta, masses, pes, quad_m)
            if got < best:
                best = got
                best_coeff = trial
                return best_coeff, best, counted["n"]
            scale *= 0.5
    return best_coeff, best, counted["n"]


def _true_descent(coeff, beta, masses, raw, gate, quad_m, cap, base, b_floor=0.0):
    """One capped steepest step on the true projected residual."""
    pes = _true_pes(raw)
    residual, _, _, _ = galerkin_cc(
        coeff, beta, masses, pes, CallCounter(), False, quad_m
    )
    n = _nodes(coeff, beta, quad_m).shape[0]
    gate.energy += n
    gate.gradient += n
    q = rigid_generators_cc(coeff, beta, masses, quad_m)
    step = -residual
    if q.shape[1]:
        flat = step.reshape(-1)
        flat = flat - q @ (q.T @ flat)
        step = flat.reshape(coeff.shape)
    peak = float(np.max(np.abs(step))) if step.size else 0.0
    if peak > cap:
        step = step * (cap / peak)
    best = coeff
    best_res = base
    scale = 1.0
    for _ in range(6):
        trial = coeff + scale * step
        got = projected_residual(trial, beta, masses, pes, quad_m)
        n = _nodes(trial, beta, quad_m).shape[0]
        gate.energy += n
        gate.gradient += n
        if got < best_res and _b_ok(trial, beta, masses, b_floor, None):
            best = trial
            best_res = got
            break
        scale *= 0.5
    return best
