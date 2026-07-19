#!/usr/bin/env python3
"""Verify the closed-form dihedral gradient against the code's atan2 form.

The retraction Jacobian evaluates the dihedral primitive's gradient with 12
directional passes (4 atoms x 3 dims) through the derivative of

    phi = atan2( b2 . (n1 x n2), |b2| (n1 . n2) ),
    b1 = b - a, b2 = c - b, b3 = d - c, n1 = b1 x b2, n2 = b2 x b3,

which matches gpr::geometry primitiveValue. The closed form for the SAME sign convention, with
A = |b2| n1 / |n1|^2, D = |b2| n2 / |n2|^2, p = (b1.b2)/|b2|^2,
q = (b3.b2)/|b2|^2 (derived via dphi/db2 = -p A - q D, established
symbolically to machine precision):

    dphi/da = -A
    dphi/db = (1 + p) A + q D
    dphi/dc = -p A - (1 + q) D
    dphi/dd = D

Checks: (1) analytic vs central finite difference of the atan2 value on
random geometries; (2) translation invariance (gradient rows sum to zero);
(3) infinitesimal-rotation invariance.
"""
import numpy as np

rng = np.random.default_rng(20260719)


def value(x):
    a, b, c, d = x.reshape(4, 3)
    b1, b2, b3 = b - a, c - b, d - c
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    numer = b2 @ np.cross(n1, n2)
    denom = np.linalg.norm(b2) * (n1 @ n2)
    return np.arctan2(numer, denom)


def grad_analytic(x):
    a, b, c, d = x.reshape(4, 3)
    b1, b2, b3 = b - a, c - b, d - c
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    nb2 = np.linalg.norm(b2)
    A = nb2 * n1 / (n1 @ n1)
    D = nb2 * n2 / (n2 @ n2)
    p = (b1 @ b2) / (nb2 * nb2)
    q = (b3 @ b2) / (nb2 * nb2)
    ga = -A
    gb = (1.0 + p) * A + q * D
    gc = -p * A - (1.0 + q) * D
    gd = D
    return np.concatenate([ga, gb, gc, gd])


def grad_fd(x, h=1e-6):
    g = np.zeros(12)
    for i in range(12):
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        vp, vm = value(xp), value(xm)
        dv = vp - vm
        # wrap through the branch cut
        if dv > np.pi:
            dv -= 2 * np.pi
        elif dv < -np.pi:
            dv += 2 * np.pi
        g[i] = dv / (2 * h)
    return g


max_err = 0.0
for _ in range(200):
    x = rng.normal(scale=2.0, size=12)
    # reject near-degenerate configurations the code also rejects
    a, b, c, d = x.reshape(4, 3)
    b1, b2, b3 = b - a, c - b, d - c
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    if min(np.linalg.norm(n1), np.linalg.norm(n2), np.linalg.norm(b2)) < 0.3:
        continue
    ga = grad_analytic(x)
    gf = grad_fd(x)
    err = np.max(np.abs(ga - gf)) / max(1.0, np.max(np.abs(gf)))
    max_err = max(max_err, err)
    assert err < 5e-9, (err, x)
    # translation invariance
    assert np.abs(ga.reshape(4, 3).sum(axis=0)).max() < 1e-12
    # rotation invariance: gradient orthogonal to rigid rotation modes
    for axis in np.eye(3):
        rot = np.concatenate([np.cross(axis, r) for r in x.reshape(4, 3)])
        assert abs(ga @ rot) < 1e-9

print(f"max relative gradient error vs finite difference: {max_err:.3e}")
print("ALL_CHECKS_PASS")
