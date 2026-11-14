# SPDX-License-Identifier: MIT
"""Finite-difference Hessians of a computed gradient, and their step.

The five-point central difference of a gradient g along e_i is

    D(h) = (8 (g(x + h) - g(x - h)) - (g(x + 2h) - g(x - 2h))) / (12 h).

Its truncation error is h^4 g^(5) / 30. A gradient error of at most δ in
each of the four calls adds at most (8 * 2 + 2) δ / (12 h) = 1.5 δ / h.
The sum h^4 G5 / 30 + 1.5 δ / h is least at

    h* = (11.25 δ / G5)^(1/5),

with G5 the largest fifth derivative of a gradient component.

δ is measured with ECnoise (Moré and Wild, SIAM J. Sci. Comput. 33, 1292
(2011)): the k-th difference of equally spaced samples of a smooth function
vanishes with the spacing, so the scaled k-th differences of the computed
values estimate the noise. G5 comes from the stencil itself:
D(h) - D(h/2) = -h^4 g^(5) / 32 + O(h^6).
"""

from __future__ import annotations

import math

import numpy as np

# Moré and Wild, section 6: deterministic simulations, m = 8 intervals.
ECNOISE_INTERVALS = 8
# Moré and Wild, section 3: three consecutive σ_k within a factor of 4.
ECNOISE_SPREAD = 4.0
STENCIL_ORDER = 4


def displaced(x, h, stencil):
    """Displaced geometries for a batch of Hessians, axis-major per centre."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    _, d = x.shape
    offsets = (1.0, -1.0) if stencil == 3 else (1.0, -1.0, 2.0, -2.0)
    eye = np.eye(d)
    geo = np.concatenate(
        [x[:, None, :] + (o * h) * eye[None, :, :] for o in offsets], axis=1
    )
    return geo.reshape(-1, d)


def assemble(grad, n, d, h, stencil):
    """Symmetrised Hessians from the gradients at ``displaced`` geometries."""
    g = np.asarray(grad, dtype=np.float64).reshape(n, 2 if stencil == 3 else 4, d, d)
    if stencil == 3:
        acc = (g[:, 0] - g[:, 1]) / (2.0 * h)
    else:
        acc = (8.0 * (g[:, 0] - g[:, 1]) - (g[:, 2] - g[:, 3])) / (12.0 * h)
    return 0.5 * (acc + np.transpose(acc, (0, 2, 1)))


def hessians(raw, x, h, stencil=5):
    """Finite-difference Hessians at every row of ``x`` through one batched call."""
    if stencil not in (3, 5):
        raise ValueError("stencil is 3 or 5")
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    n, d = x.shape
    _, grad, _ = raw(displaced(x, h, stencil), 1)
    return assemble(grad, n, d, h, stencil)


def ecnoise(values):
    """Noise level of equally spaced samples by the ECnoise rule.

    ``values`` has shape (m + 1, c): m + 1 samples of c components.
    σ_k^2 = γ_k / (m + 1 - k) Σ_i (Δ^k f_i)^2 with γ_k = (k!)^2 / (2k)!.
    The level is σ_k at the lowest k where σ_k, σ_{k+1} and σ_{k+2} lie
    within a factor of 4 and the k-th differences take both signs.
    Returns (σ, k, inform) per component. inform follows ECNoise.m: 1 when
    a level is found, 2 when half the first differences vanish (the spacing
    is too small), 3 when no order qualifies (the spacing is too large).
    σ = nan and k = 0 unless inform is 1. ECNoise.m also returns 3 when the
    values differ by more than a tenth of their magnitude. That test is
    left out here because gradient components pass through zero along a
    line, and the difference table removes the smooth part either way.
    """
    f = np.asarray(values, dtype=np.float64)
    if f.ndim == 1:
        f = f[:, None]
    m = f.shape[0] - 1
    sig = np.zeros((m + 1, f.shape[1]))
    both = np.zeros((m + 1, f.shape[1]), dtype=bool)
    diff = f.copy()
    flat = None
    for k in range(1, m + 1):
        diff = np.diff(diff, axis=0)
        if k == 1:
            flat = np.sum(diff == 0.0, axis=0) >= (m + 1) / 2.0
        gamma = math.factorial(k) ** 2 / math.factorial(2 * k)
        sig[k] = np.sqrt(gamma * np.mean(diff * diff, axis=0))
        both[k] = np.min(diff, axis=0) * np.max(diff, axis=0) < 0.0
    level = np.full(f.shape[1], np.nan)
    order = np.zeros(f.shape[1], dtype=int)
    inform = np.full(f.shape[1], 3, dtype=int)
    for c in range(f.shape[1]):
        if flat[c]:
            inform[c] = 2
            continue
        for k in range(1, m - 1):
            trio = sig[k : k + 3, c]
            if np.max(trio) <= ECNOISE_SPREAD * np.min(trio) and both[k, c]:
                level[c] = sig[k, c]
                order[c] = k
                inform[c] = 1
                break
    return level, order, inform


def _line_samples(raw, centres, dirs, spacing):
    """Gradients at centre + (i - m/2) s p, i = 0..m, for each (centre, p, s)."""
    m = ECNOISE_INTERVALS
    offs = (np.arange(m + 1) - m / 2.0)[None, :] * spacing[:, None]
    geo = centres[:, None, :] + offs[:, :, None] * dirs[:, None, :]
    d = centres.shape[1]
    _, grad, _ = raw(geo.reshape(-1, d), 1)
    return grad.reshape(centres.shape[0], m + 1, d)


def gradient_noise(raw, points, spacing, seed):
    """Largest ECnoise level of the gradient over points, directions and components.

    Each point is sampled along the d columns of a random orthonormal basis,
    x + (i - m/2) s p for i = 0..m with m = 8, starting at s = ``spacing``.
    A line where some component reports "spacing too large" is sampled
    again at s/100, the remedy ECNoise.m prints, until every component has
    a level or the spacing no longer moves the coordinates. Components left
    without a level are counted and kept out of the maximum.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    n, d = pts.shape
    rng = np.random.default_rng(seed)
    dirs = np.stack([np.linalg.qr(rng.standard_normal((d, d)))[0].T for _ in range(n)])
    scale = float(np.max(np.abs(pts)))
    spacing = np.full((n, d), float(spacing))
    level = np.full((n, d, d), np.nan)
    inform = np.full((n, d, d), 3, dtype=int)
    used = np.zeros((n, d))
    todo = np.ones((n, d), dtype=bool)
    while np.any(todo):
        idx = np.argwhere(todo)
        grad = _line_samples(
            raw,
            pts[idx[:, 0]],
            dirs[idx[:, 0], idx[:, 1]],
            spacing[idx[:, 0], idx[:, 1]],
        )
        for row, (i, j) in enumerate(idx):
            sig, _order, info = ecnoise(grad[row])
            level[i, j] = sig
            inform[i, j] = info
            used[i, j] = spacing[i, j]
        retry = todo & np.any(inform == 3, axis=2)
        spacing = np.where(retry, spacing / 100.0, spacing)
        retry &= scale + spacing > scale
        todo = retry
    rows = []
    worst = 0.0
    for i in range(n):
        found = level[i][inform[i] == 1]
        value = float(np.max(found)) if found.size else math.nan
        rows.append(
            {
                "point": i,
                "noise": value,
                "detected": int(found.size),
                "components": d * d,
                "spacings": sorted({float(s) for s in used[i]}),
            }
        )
        if found.size:
            worst = max(worst, value)
    return worst, rows


def fifth_derivative(raw, points, h0):
    """Largest abs(g^(5)) over points from a halving ladder of five-point Hessians.

    Steps are h_j = h0 / 2^j. At each point Δ_j = max abs(D(h_j) - D(h_{j+1}))
    and the observed order is o_j = log2(Δ_j / Δ_{j+1}). Δ_j is clean when
    o_{j-1} and o_j both round to 4, the order of the stencil. Halving stops
    once every point has a run of clean differences followed by an order
    that no longer rounds to 4, which is the noise regime. G5 is the largest
    32 Δ_j / h_j^4 over the first clean run. A step that no longer moves the
    largest coordinate ends the ladder without an estimate.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    scale = float(np.max(np.abs(pts)))
    steps = [float(h0)]
    ladder = [hessians(raw, pts, steps[0], 5)]
    while True:
        steps.append(0.5 * steps[-1])
        if scale + steps[-1] == scale:
            raise RuntimeError("no step pair shows fourth-order truncation")
        ladder.append(hessians(raw, pts, steps[-1], 5))
        rows = _clean_differences(steps, ladder)
        if rows is not None:
            break
    worst = max(r["g5"] for r in rows)
    return worst, rows


def _clean_differences(steps, ladder):
    if len(steps) < 4:
        return None
    rows = []
    for i in range(ladder[0].shape[0]):
        deltas = [
            float(np.max(np.abs(ladder[j][i] - ladder[j + 1][i])))
            for j in range(len(steps) - 1)
        ]
        orders = [
            math.log2(deltas[j] / deltas[j + 1]) if deltas[j + 1] > 0.0 else math.inf
            for j in range(len(deltas) - 1)
        ]
        fourth = [
            round(o) == STENCIL_ORDER if math.isfinite(o) else False for o in orders
        ]
        clean = [j for j in range(1, len(deltas) - 1) if fourth[j - 1] and fourth[j]]
        if not clean:
            return None
        run = clean[:1]
        for j in clean[1:]:
            if j != run[-1] + 1:
                break
            run.append(j)
        if all(fourth[run[-1] + 1 :]):
            return None
        clean = run
        g5 = max(32.0 * deltas[j] / steps[j] ** 4 for j in clean)
        rows.append(
            {
                "point": i,
                "steps": steps,
                "deltas": deltas,
                "orders": orders,
                "clean": clean,
                "g5": g5,
            }
        )
    return rows


def optimal_step(delta, g5):
    """h* = (11.25 δ / G5)^(1/5) for the five-point stencil."""
    return float((11.25 * float(delta) / float(g5)) ** 0.2)
