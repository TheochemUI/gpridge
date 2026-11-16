"""Half-ring bead instanton on banded LU factors.

ring.py holds the folded-ring algebra and a dense rate. Both sectors are
block tridiagonal with scalar off-diagonal blocks, so their bandwidth is
the coordinate dimension d. LAPACK's banded LU with partial pivoting
(dgbtrf) factors them in O(m d^3) operations and O(m d^2) memory, which is
what a ring of thousands of beads needs.

Projected determinant. For orthonormal Q (n by k),

    det(Q_perp^T A Q_perp) = det(A) det(Q^T A^{-1} Q),

the Schur complement of the bordered matrix [[A, Q], [Q^T, 0]]. Both
factors come from one LU. A pivot that is small because A is nearly
singular along span(Q) enters det(A), and through the triangular solves
it enters the inverse of Q^T A^{-1} Q, so it cancels in the product.

Newton step. A solve with that LU loses the cancellation: the null
components of A^{-1} r are large and are subtracted afterwards. The even
step is therefore solved with the rigid motions of bead 0 held fixed,
[[0, C^T], [C, A]] with C the six rigid generators of bead 0. C touches
one block, so the bordered matrix stays banded, and C^T V is nonsingular
for the collective rigid modes V, so the matrix is too. A step in this
gauge differs from the Eckart-bordered step by a rigid motion of the
ring, which changes neither the residual norm nor the rate.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg.lapack import dgbtrf, dgbtrs

from .ring import Ring, expand, fourier_resample, multiplicity

MACHINE_EPS = 2.0**-52


def _band(n, kl, ku, rows, cols, vals):
    ab = np.zeros((2 * kl + ku + 1, n))
    ab[kl + ku + rows - cols, cols] = vals
    return ab


def _block_entries(diag, off, start=0):
    nb, d, _ = diag.shape
    a, b = np.meshgrid(np.arange(d), np.arange(d), indexing="ij")
    k = np.arange(nb)[:, None, None]
    rows = [(start + k * d + a[None]).ravel()]
    cols = [(start + k * d + b[None]).ravel()]
    vals = [np.asarray(diag, dtype=np.float64).ravel()]
    if nb > 1:
        e = np.arange(d)[None, :]
        kk = np.arange(nb - 1)[:, None]
        upper = start + kk * d + e
        lower = start + (kk + 1) * d + e
        val = np.repeat(np.asarray(off, dtype=np.float64)[:, None], d, axis=1)
        rows += [upper.ravel(), lower.ravel()]
        cols += [lower.ravel(), upper.ravel()]
        vals += [val.ravel(), val.ravel()]
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


def block_matvec(diag, off, v):
    """y = A v for the block tridiagonal A with scalar off-diagonal blocks."""
    nb, d, _ = diag.shape
    x = np.asarray(v, dtype=np.float64).reshape(nb, d, -1)
    y = np.einsum("kab,kbj->kaj", diag, x)
    off = np.asarray(off, dtype=np.float64)[:, None, None]
    y[:-1] += off * x[1:]
    y[1:] += off * x[:-1]
    return y.reshape(np.shape(v))


class BandLU:
    """dgbtrf factors of a banded matrix, with its log abs(det) and sign."""

    def __init__(self, ab, kl, ku):
        n = ab.shape[1]
        self.kl, self.ku, self.n = int(kl), int(ku), int(n)
        self.lu, self.piv, info = dgbtrf(ab, kl, ku)
        if info < 0:
            raise ValueError(f"dgbtrf argument {-info} is invalid")
        if info > 0:
            raise ZeroDivisionError(
                f"dgbtrf: U[{info - 1}, {info - 1}] is exactly zero"
            )
        dg = self.lu[kl + ku, :n]
        # scipy's dgbtrf wrapper returns zero-based pivot rows.
        swaps = int(np.sum(self.piv[:n] != np.arange(n)))
        self.logabs = float(np.sum(np.log(np.abs(dg))))
        self.sign = int(np.prod(np.sign(dg))) * (-1 if swaps % 2 else 1)

    def solve(self, b):
        b = np.asarray(b, dtype=np.float64)
        x, info = dgbtrs(self.lu, self.kl, self.ku, b.reshape(self.n, -1), self.piv)
        if info != 0:
            raise ValueError(f"dgbtrs argument {-info} is invalid")
        return x.reshape(b.shape)


def factor(diag, off):
    d = diag.shape[1]
    n = diag.shape[0] * d
    rows, cols, vals = _block_entries(diag, off)
    return BandLU(_band(n, d, d, rows, cols, vals), d, d)


def projected_logdet(diag, off, q, lu=None):
    """log abs(det) and sign of A compressed to the complement of orthonormal Q."""
    lu = factor(diag, off) if lu is None else lu
    q = np.asarray(q, dtype=np.float64).reshape(lu.n, -1)
    schur = q.T @ lu.solve(q)
    sign, logabs = np.linalg.slogdet(schur)
    return lu.logabs + float(logabs), lu.sign * int(sign)


def phase_vector(diag, off, t0, lu=None):
    """Eigenvector of the odd sector nearest zero, by inverse iteration from t0.

    The iteration stops when the change between successive unit vectors
    stops contracting. The Rayleigh quotient is returned with the vector.
    """
    lu = factor(diag, off) if lu is None else lu
    v = np.asarray(t0, dtype=np.float64).reshape(-1)
    v = v / np.linalg.norm(v)
    previous = None
    steps = 0
    while True:
        w = lu.solve(v)
        w /= np.linalg.norm(w)
        if float(w @ v) < 0.0:
            w = -w
        steps += 1
        change = float(np.linalg.norm(w - v))
        v = w
        if change == 0.0 or (previous is not None and change >= previous):
            break
        previous = change
    lam = float(v @ block_matvec(diag, off, v))
    return v, lam, steps


def _generators(frames, masses, com):
    """Mass-weighted translations and rotations about ``com`` of each frame, (n, d, 6)."""
    n, d = frames.shape
    pos = frames.reshape(n, d // 3, 3) - com[None, None, :]
    root = np.sqrt(np.asarray(masses, dtype=np.float64).reshape(d // 3, 3)[:, 0])
    out = np.zeros((n, d // 3, 3, 6))
    eye = np.eye(3)
    for a in range(3):
        out[:, :, a, a] = root[None, :]
        out[:, :, :, 3 + a] = root[None, :, None] * np.cross(eye[a], pos)
    return out.reshape(n, d, 6)


def _com(frame, masses):
    m = np.asarray(masses, dtype=np.float64).reshape(-1, 3)[:, 0]
    pos = np.asarray(frame, dtype=np.float64).reshape(-1, 3)
    return np.sum(m[:, None] * pos, axis=0) / np.sum(m)


def even_eckart(ring):
    """Collective rigid motions of the full ring in even-sector coordinates, (m d, 6).

    The full ring rotates about its centre of mass, which is the mean of the
    frame centres weighted by the fold multiplicities.
    """
    mult = multiplicity(ring.m)
    centres = np.array([_com(frame, ring.mass) for frame in ring.u])
    com = np.sum(mult[:, None] * centres, axis=0) / np.sum(mult)
    raw = _generators(ring.u, ring.mass, com) * ring.c[:, None, None]
    q, _r = np.linalg.qr(raw.reshape(-1, 6))
    return q


def bead_gauge(frame, masses):
    """Orthonormal rigid generators of one frame about its own centre, (d, 6)."""
    raw = _generators(np.asarray(frame)[None, :], masses, _com(frame, masses))[0]
    q, _r = np.linalg.qr(raw)
    return q


def pinned_step(diag, off, rhs, gauge):
    """Solve A dy = rhs with C^T dy = 0, C the generators ``gauge`` of block 0."""
    nb, d, _ = diag.shape
    k = gauge.shape[1]
    n = k + nb * d
    rows, cols, vals = _block_entries(diag, off, start=k)
    a, b = np.meshgrid(np.arange(k), np.arange(d), indexing="ij")
    g = np.asarray(gauge, dtype=np.float64).T
    rows = np.concatenate([rows, a.ravel(), k + b.ravel()])
    cols = np.concatenate([cols, k + b.ravel(), a.ravel()])
    vals = np.concatenate([vals, g.ravel(), g.ravel()])
    width = d + k - 1
    lu = BandLU(_band(n, width, width, rows, cols, vals), width, width)
    sol = lu.solve(
        np.concatenate([np.zeros(k), np.asarray(rhs, dtype=np.float64).reshape(-1)])
    )
    return sol[k:]


def mean_inertia(ring):
    """Inertia tensor averaged over the N beads of the full ring, each about its own centre."""
    m_atom = ring.mass.reshape(-1, 3)[:, 0]
    total = np.zeros((3, 3))
    for frame, weight in zip(ring.u, ring.mult):
        pos = frame.reshape(-1, 3) - _com(frame, ring.mass)
        inner = np.einsum("a,ai,aj->ij", m_atom, pos, pos)
        total += weight * (np.eye(3) * np.trace(inner) - inner)
    return total / ring.n


def rate(u, energy, hs, beta, masses, e_ts, log_2sinh_ts, log_det_i_ts):
    """ln κ of a folded ring of a nonlinear molecule, with the terms that build it.

    log κ = raw + phase_log + log_rot + log_2sinh_ts - action, with
    raw = 7 log N - (N d - 7) log β_N - (la + lb) / 2, la and lb the even
    and odd log-determinants with the six Eckart modes and the phase mode
    removed, and log_rot = (log det I_avg - log det I_ts) / 2.
    """
    ring = Ring(u, beta, masses)
    de, oe = ring.even_blocks(hs)
    do, oo = ring.odd_blocks(hs)
    q = even_eckart(ring)
    la, sign_a = projected_logdet(de, oe, q)
    lu_odd = factor(do, oo)
    t, lam, steps = phase_vector(do, oo, ring.centred_tangent(), lu=lu_odd)
    lb, sign_b = projected_logdet(do, oo, t[:, None], lu=lu_odd)
    rank = q.shape[1]
    n_terms = ring.n * ring.d - rank - 1
    raw = (rank + 1) * np.log(ring.n) - n_terms * np.log(ring.beta_n) - 0.5 * (la + lb)
    bn = ring.bn()
    phase_log = 0.5 * np.log(2.0 * np.pi * bn * ring.n / ring.beta)
    i_avg = mean_inertia(ring)
    log_rot = 0.5 * (float(np.linalg.slogdet(i_avg)[1]) - float(log_det_i_ts))
    action = ring.action(np.asarray(energy, dtype=np.float64), float(e_ts))
    log_k = raw + phase_log + log_rot + float(log_2sinh_ts) - action
    return {
        "N": int(ring.n),
        "m": int(ring.m),
        "ln": float(log_k),
        "raw": float(raw),
        "phase_log": float(phase_log),
        "log_rot": float(log_rot),
        "log_2sinh": float(log_2sinh_ts),
        "action": float(action),
        "bn": float(bn),
        "logdet_even": float(la),
        "logdet_odd": float(lb),
        "sign_even": int(sign_a),
        "sign_odd": int(sign_b),
        "phase_eigenvalue": float(lam),
        "phase_steps": int(steps),
    }


def ring_gradient(ring, gpot):
    return np.asarray(gpot, dtype=np.float64) + ring.spring_force()


def chord_newton(raw, u, beta, masses, hs):
    """Newton on the folded ring with a fixed Jacobian built from ``hs``.

    Each step solves the even sector in the gauge of bead 0. A step is
    taken in full and kept while it lowers max abs(G) / sqrt(M) by more than a
    relative sqrt(machine epsilon). The first step that does not is the
    noise floor of the gradient and ends the iteration.
    """
    u = np.array(u, dtype=np.float64, copy=True)
    ring = Ring(u, beta, masses)
    de, oe = ring.even_blocks(hs)
    energy, gpot, _ = raw(u, 1)
    gmax = ring.max_mw_gradient(gpot)
    hist = [{"residual": gmax}]
    while True:
        rhs = -ring.even_vector(ring_gradient(ring, gpot))
        dy = pinned_step(de, oe, rhs, bead_gauge(u[0], masses))
        trial = u + ring.from_even(dy)
        t_ring = Ring(trial, beta, masses)
        e_t, g_t, _ = raw(trial, 1)
        t_max = t_ring.max_mw_gradient(g_t)
        hist[-1]["trial_residual"] = t_max
        hist[-1]["step_max"] = float(np.max(np.abs(trial - u)))
        if not t_max < gmax * (1.0 - np.sqrt(MACHINE_EPS)):
            hist[-1]["accepted"] = False
            return u, energy, gpot, hist
        hist[-1]["accepted"] = True
        u, ring, energy, gpot, gmax = trial, t_ring, e_t, g_t, t_max
        hist.append({"residual": gmax})


def resample(u, hs, m_new):
    """Spectral resampling of frames and of their Hessians onto m_new frames."""
    m, d = u.shape
    frames = fourier_resample(u, m_new)
    hess = fourier_resample(np.asarray(hs).reshape(m, d * d), m_new).reshape(
        m_new, d, d
    )
    return frames, 0.5 * (hess + np.transpose(hess, (0, 2, 1)))


__all__ = [
    "BandLU",
    "bead_gauge",
    "block_matvec",
    "chord_newton",
    "even_eckart",
    "expand",
    "factor",
    "mean_inertia",
    "phase_vector",
    "pinned_step",
    "projected_logdet",
    "rate",
    "resample",
]
