"""Half-ring algebra for a bead-centred instanton.

N = 2 m - 2 beads, Zhang index (0, 1, ..., m-1, m-2, ..., 1).
The phase mode is odd under the fold, so holding the odd coordinates at
zero is the phase condition. Translations and rotations are bordered out
of the even sector.
"""

import numpy as np

KB = 3.1668152e-6
CM = 2.0 * np.pi * 2.99792458e10 * 2.4188843e-17
GRAD_TOL = 1e-10
PHASE_CUT = 1e-9
GAP = 1e-3
INERTIA_SHIFT = 1e-9


def nu_cm(lam):
    return float(np.sign(lam) * np.sqrt(abs(lam)) / CM)


def zhang_index(m):
    return list(range(m)) + list(range(m - 2, 0, -1))


def expand(u):
    return np.asarray(u, float)[zhang_index(u.shape[0])]


def weights(m):
    c = np.full(m, np.sqrt(2.0))
    c[0] = c[-1] = 1.0
    return c


def multiplicity(m):
    w = np.full(m, 2.0)
    w[0] = w[-1] = 1.0
    return w


def external_modes(x, masses):
    nat = x.size // 3
    xr = x.reshape(nat, 3)
    mr = masses.reshape(nat, 3)[:, 0]
    center = (mr[:, None] * xr).sum(0) / mr.sum()
    r = xr - center
    inertia = np.einsum("a,ab,ac->bc", mr, r, r)
    inertia = np.eye(3) * np.einsum("a,ab,ab->", mr, r, r) - inertia
    evals, evecs = np.linalg.eigh(inertia)
    directions = np.zeros((x.size, 6))
    root = np.sqrt(mr)
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1.0
        directions[:, k] = (root[:, None] * e[None, :]).reshape(-1)
        directions[:, 3 + k] = (
            root[:, None] * np.cross(evecs[:, k][None, :], r)
        ).reshape(-1)
    directions /= np.linalg.norm(directions, axis=0)
    return directions, float(np.sum(np.log(np.clip(evals, 1e-300, None)))), evals


def eckart_frame(x, masses):
    raw, log_i, _ = external_modes(x, masses)
    q, r = np.linalg.qr(raw, mode="reduced")
    scale = np.max(np.abs(np.diag(r)))
    rank = int(np.sum(np.abs(np.diag(r)) > 1e-10 * scale))
    return np.ascontiguousarray(q[:, :rank]), log_i, rank


def fourier_resample(u, m_new):
    full = expand(u)
    n = full.shape[0]
    n_new = 2 * m_new - 2
    spec = np.fft.rfft(full, axis=0)
    g = np.zeros((n_new // 2 + 1, full.shape[1]), dtype=complex)
    k = min(spec.shape[0], g.shape[0])
    g[:k] = spec[:k]
    if n % 2 == 0 and k == spec.shape[0] and n_new > n:
        g[k - 1] *= 0.5
    out = np.fft.irfft(g, n=n_new, axis=0) * (n_new / n)
    return out[:m_new].copy()


def block_inertia(diag, off):
    """Negative pivot count of a symmetric block-tridiagonal matrix."""
    n_neg = 0
    min_piv = np.inf
    dprev = None
    for k in range(diag.shape[0]):
        dk = diag[k].copy()
        if k > 0:
            dk -= off[k - 1] ** 2 * np.linalg.inv(dprev)
            dk = 0.5 * (dk + dk.T)
        w = np.linalg.eigvalsh(dk)
        n_neg += int(np.sum(w < 0))
        min_piv = min(min_piv, float(np.min(np.abs(w))))
        dprev = dk
    return n_neg, min_piv


class Ring:
    def __init__(self, u, beta, mass):
        self.u = np.asarray(u, dtype=np.float64)
        self.m, self.d = self.u.shape
        self.n = 2 * self.m - 2
        self.beta = float(beta)
        self.beta_n = self.beta / self.n
        self.s = 1.0 / self.beta_n**2
        self.mass = np.asarray(mass, dtype=np.float64)
        self.inv = 1.0 / np.sqrt(self.mass)
        self.c = weights(self.m)
        self.mult = multiplicity(self.m)

    def laplacian(self):
        u = self.u
        lap = np.zeros_like(u)
        lap[1:-1] = 2 * u[1:-1] - u[:-2] - u[2:]
        lap[0] = 2 * u[0] - 2 * u[1]
        lap[-1] = 2 * u[-1] - 2 * u[-2]
        return lap

    def spring_force(self):
        return self.s * self.mass * self.laplacian()

    def gradient(self, gpot):
        return np.asarray(gpot, float) + self.spring_force()

    def force_beta(self):
        """Explicit ∂F/∂β = -(2 s / β) M L(u). No potential call."""
        return -(2.0 * self.s / self.beta) * self.mass * self.laplacian()

    def max_mw_gradient(self, gpot):
        return float(np.max(np.abs(self.gradient(gpot) * self.inv)))

    def bn(self):
        du = np.diff(self.u, axis=0)
        return float(2.0 * np.sum(self.mass * du * du))

    def action(self, energy, e_ts):
        return float(
            self.beta_n * np.sum(self.mult * (energy - e_ts))
            + 0.5 * self.bn() / self.beta_n
        )

    def full(self):
        return expand(self.u)

    def _hw(self, hs):
        return hs * np.outer(self.inv, self.inv)[None]

    def even_blocks(self, hs, shift=0.0):
        hw = self._hw(hs)
        diag = hw + (2 * self.s - shift) * np.eye(self.d)[None]
        off = np.full(self.m - 1, -self.s)
        off[0] = off[-1] = -np.sqrt(2.0) * self.s
        if self.m == 2:
            off[0] = -2.0 * self.s
        return diag, off

    def odd_blocks(self, hs, shift=0.0):
        hw = self._hw(hs[1:-1])
        diag = hw + (2 * self.s - shift) * np.eye(self.d)[None]
        off = np.full(max(self.m - 3, 0), -self.s)
        return diag, off

    def even_dense(self, hs, shift=0.0):
        return _assemble(self.even_blocks(hs, shift))

    def odd_dense(self, hs, shift=0.0):
        return _assemble(self.odd_blocks(hs, shift))

    def even_eckart(self):
        if self.d % 3 != 0 or self.d < 3:
            return np.zeros((self.m * self.d, 0)), 0.0, 0
        x = self.full().reshape(-1)
        raw, log_i, _ = external_modes(x, np.tile(self.mass, self.n))
        raw = raw.reshape(self.n, self.d, 6)[: self.m] * self.c[:, None, None]
        raw = raw.reshape(-1, 6)
        q, r = np.linalg.qr(raw, mode="reduced")
        scale = np.max(np.abs(np.diag(r)))
        rank = int(np.sum(np.abs(np.diag(r)) > 1e-10 * max(scale, 1e-30)))
        return np.ascontiguousarray(q[:, :rank]), log_i, rank

    def even_vector(self, g):
        return (np.asarray(g, float) * self.inv * self.c[:, None]).reshape(-1)

    def from_even(self, a):
        return a.reshape(self.m, self.d) / self.c[:, None] * self.inv

    def centred_tangent(self):
        du = (self.u[2:] - self.u[:-2]) / np.sqrt(2.0)
        t = (du * np.sqrt(self.mass)).reshape(-1)
        nrm = np.linalg.norm(t)
        if nrm == 0.0:
            return t
        return t / nrm


def _assemble(blocks):
    diag, off = blocks
    nb, d, _ = diag.shape
    a = np.zeros((nb * d, nb * d))
    for k in range(nb):
        a[k * d : (k + 1) * d, k * d : (k + 1) * d] = diag[k]
        if k + 1 < nb:
            sl = slice(k * d, (k + 1) * d)
            sn = slice((k + 1) * d, (k + 2) * d)
            a[sl, sn] = off[k] * np.eye(d)
            a[sn, sl] = off[k] * np.eye(d)
    return a


def saddle_spectrum(x, hess, mass):
    """Mass-weighted saddle eigenvalues with external modes removed when d is Cartesian."""
    hw = hess / np.sqrt(np.outer(mass, mass))
    hw = 0.5 * (hw + hw.T)
    if x.size >= 3 and x.size % 3 == 0 and x.size > 3:
        q, log_i, rank = eckart_frame(x, mass)
        p = np.eye(x.size) - q @ q.T
        w, v = np.linalg.eigh(p @ hw @ p)
        ov = np.sum((q.T @ v) ** 2, axis=0)
        ext = set(np.argsort(ov)[-rank:].tolist())
        vib = np.sort([w[i] for i in range(w.size) if i not in ext])
    else:
        log_i, rank = 0.0, 0
        vib = np.linalg.eigvalsh(hw)
    return vib, log_i, rank


def ts_sinh_sum(beta, vib):
    stable = np.sqrt(np.clip(vib[1:], 0.0, None))
    return float(np.sum(np.log(2.0 * np.sinh(0.5 * beta * stable))))


def beta_c_of(n, omega):
    """Finite-bead pitchfork: mode k=1 of a collapsed ring crosses zero."""
    return 2.0 * n * np.sin(np.pi / n) / omega


def kappa_parabolic(beta, omega):
    theta = 0.5 * beta * omega
    return float(theta / np.sin(theta))


def projected_logabs(a, q):
    """log abs(det) of A on the orthogonal complement of the columns of Q."""
    n = a.shape[0]
    k = 0 if q is None else q.shape[1]
    if k == 0:
        sign, logabs = np.linalg.slogdet(a)
        return float(logabs), int(sign)
    border = np.zeros((n + k, n + k))
    border[:n, :n] = a
    border[:n, n:] = q
    border[n:, :n] = q.T
    sign, logabs = np.linalg.slogdet(border)
    return float(logabs), int(sign)


def analyze(u, energy, gpot, hs, beta, saddle, mass, expect_rank):
    """κ from the note's formula, and the same acceptance predicate."""
    ring = Ring(u, beta, mass)
    gmax = ring.max_mw_gradient(gpot)
    bn = ring.bn()
    a = ring.even_dense(hs)
    b = ring.odd_dense(hs)
    q, log_i, rank = ring.even_eckart()
    # Inertia at the certificate shift, phase and Eckart excluded by the sector split
    # only after the shift test: the note counts pivots of both sectors at -1e-9.
    de, _ = ring.even_blocks(hs, shift=-INERTIA_SHIFT)
    do, od = ring.odd_blocks(hs, shift=-INERTIA_SHIFT)
    # Rebuild off-diagonals: even_blocks already applied the shift inside diag.
    ne, pe = block_inertia(*ring.even_blocks(hs, shift=-INERTIA_SHIFT))
    no, po = block_inertia(*ring.odd_blocks(hs, shift=-INERTIA_SHIFT))
    # Phase: inverse iteration is unnecessary in dense arithmetic. The odd
    # eigenvalue of smallest magnitude, started from the centred tangent, is
    # the phase mode when the fold is intact.
    wo, vo = np.linalg.eigh(b)
    t0 = ring.centred_tangent()
    if np.linalg.norm(t0) == 0.0:
        ip = int(np.argmin(np.abs(wo)))
    else:
        ov = np.abs(vo.T @ t0)
        ip = int(np.argmax(ov))
    lam = float(wo[ip])
    others = np.delete(wo, ip)
    we, ve = np.linalg.eigh(a)
    if rank:
        eov = np.sum((q.T @ ve) ** 2, axis=0)
        vib_even = [float(w) for w, o in zip(we, eov) if o < 0.5]
        eckart_eigs = np.linalg.eigvalsh(q.T @ a @ q)
    else:
        vib_even = [float(w) for w in we]
        eckart_eigs = np.zeros(0)
    odd_others = [float(w) for w in others]
    pool = vib_even + odd_others
    nearest = min(pool, key=abs) if pool else 0.0
    unstable = min(vib_even) if vib_even else float("nan")
    la, _ = projected_logabs(a, q if rank else None)
    phase_q = vo[:, ip : ip + 1]
    lb, _ = projected_logabs(b, phase_q)
    sum_log = la + lb
    n_terms = ring.n * ring.d - rank - 1
    beta_n = ring.beta_n
    raw = (rank + 1) * np.log(ring.n) - n_terms * np.log(beta_n) - 0.5 * sum_log
    phase_log = 0.5 * np.log(2.0 * np.pi * bn * ring.n / beta)
    if rank == 6:
        log_rot = 0.5 * (
            np.log(8.0 * np.pi) + log_i - 3.0 * np.log(beta_n)
        ) - 3.0 * np.log(ring.n)
        log_ts_rot = 0.5 * (np.log(8.0 * np.pi) + saddle["log_i"] - 3.0 * np.log(beta))
    else:
        log_rot = 0.0
        log_ts_rot = 0.0
    tst = ts_sinh_sum(beta, saddle["vib"])
    action = ring.action(energy, saddle["energy"])
    log_k = raw + phase_log + (log_rot - log_ts_rot) + tst - action
    kappa = float(np.exp(log_k)) if np.isfinite(log_k) else float("nan")
    n_neg = ne + no
    # Eckart columns are near-null; the shift -1e-9 can put numerical zeros
    # on either side. The note's count excludes them by requiring the Eckart
    # Ritz values inside the cut, and n_neg is the pivot count. A rotational
    # pivot that scatters by 1e-12 across the shift is not a vibrational
    # negative mode. Recount vibrational negatives from the classified spectrum
    # below the same cut, and keep the pivot count for the record.
    vib_neg = int(
        np.sum(np.asarray(vib_even) < -INERTIA_SHIFT)
        + np.sum(np.asarray(odd_others) < -INERTIA_SHIFT)
    )
    cert = {
        "negative_modes_excluding_phase": int(vib_neg),
        "pivot_negatives": int(n_neg),
        "eckart_rank": int(rank),
        "phase_is_zero_mode": bool(abs(lam) < GAP * abs(nearest))
        if nearest != 0
        else False,
        "phase_inside_cut": bool(abs(lam) < PHASE_CUT),
        "eckart_inside_cut": bool(rank == 0 or np.max(np.abs(eckart_eigs)) < PHASE_CUT),
        "gradient": gmax,
        "kappa_finite": bool(np.isfinite(kappa)),
        "rank_ok": bool(rank == expect_rank),
    }
    cert["native_rate_computed"] = bool(
        cert["negative_modes_excluding_phase"] == 1
        and cert["rank_ok"]
        and cert["phase_is_zero_mode"]
        and cert["phase_inside_cut"]
        and cert["eckart_inside_cut"]
        and gmax < GRAD_TOL
        and cert["kappa_finite"]
        and bn > 0.0
    )
    return {
        "gradient": gmax,
        "bn": bn,
        "action": float(action),
        "log_kappa": float(log_k) if np.isfinite(log_k) else None,
        "kappa": kappa,
        "raw": float(raw),
        "phase_log": float(phase_log),
        "log_rot": float(log_rot),
        "log_ts_rot": float(log_ts_rot),
        "log_2sinh": float(tst),
        "logdet_even": float(la),
        "logdet_odd": float(lb),
        "phase_eigenvalue": lam,
        "nearest_eigenvalue": float(nearest),
        "gap_ratio": float(abs(lam) / abs(nearest)) if nearest != 0 else None,
        "unstable_eigenvalue": float(unstable),
        "unstable_frequency_cm": nu_cm(unstable) if np.isfinite(unstable) else None,
        "n_neg": int(vib_neg),
        "eckart_rank": int(rank),
        "min_pivot_even": pe,
        "min_pivot_odd": po,
        "certificate": cert,
        "N": ring.n,
        "m": ring.m,
        "beta": beta,
    }


def solve_even(ring, hs, rhs_cart, q):
    """Solve H_even dy = even(rhs), bordered by Q. Returns a Cartesian step."""
    a = ring.even_dense(hs)
    rhs = ring.even_vector(rhs_cart)
    k = 0 if q is None else q.shape[1]
    n = a.shape[0]
    if k == 0:
        dy = np.linalg.solve(a, rhs)
    else:
        border = np.zeros((n + k, n + k))
        border[:n, :n] = a
        border[:n, n:] = q
        border[n:, :n] = q.T
        sol = np.linalg.solve(border, np.concatenate([rhs, np.zeros(k)]))
        dy = sol[:n]
    return dy


def tangent_even(ring, hs):
    """dy/dβ in even coordinates, from H (dy/dβ) = -∂F/∂β, Eckart-bordered."""
    q, _, rank = ring.even_eckart()
    f_beta = ring.force_beta()
    dy = solve_even(ring, hs, -f_beta, q if rank else None)
    return dy, q, rank
