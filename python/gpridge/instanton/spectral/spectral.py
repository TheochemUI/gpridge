"""Spectral instanton: cosine (half-orbit Chebyshev) Newton and ring-polymer kappa.

The closed bounce is::

    x_a(tau) = sum_{k=0}^{K-1} c_{k a} cos(2 pi k tau / beta).

Stationarity is the Fourier-Galerkin condition on m x'' = grad V, solved by a
bordered Newton method in the coefficient vector. The tunneling factor is the
N -> infinity limit of the ring-polymer expression: the fluctuation piece is
the Hill determinant in src/hill.py.
"""

import math

import numpy as np

try:
    # Package import. The Hill tests also load this file as a top-level
    # module, after putting this directory on sys.path.
    from .cc_galerkin import numerical_rank
    from .hill import hill_log_ratio
    from .quadrature import (
        fixed_count,
        richardson_ladder,
        section_ladder,
        section_start,
        start_count,
    )
except ImportError:
    from cc_galerkin import numerical_rank
    from hill import hill_log_ratio
    from quadrature import (
        fixed_count,
        richardson_ladder,
        section_ladder,
        section_start,
        start_count,
    )

# The same k_B (Hartree/K) used by the bead ladders being compared.
KB_DEFAULT = 3.1668152e-6


class CallCounter:
    def __init__(self):
        self.energy = 0
        self.gradient = 0
        self.hessian = 0

    def add(self, n, deriv):
        self.energy += n
        if deriv >= 1:
            self.gradient += n
        if deriv >= 2:
            self.hessian += n

    def as_dict(self):
        return {
            "energy": self.energy,
            "gradient": self.gradient,
            "hessian": self.hessian,
        }


def cosine_path(coeff, beta, tau):
    """coeff (K, d), tau (nq,) -> x (nq, d), velocity (nq, d)."""
    k = np.arange(coeff.shape[0])
    omega = 2.0 * math.pi / beta
    phase = omega * np.outer(tau, k)
    cos = np.cos(phase)
    sin = np.sin(phase)
    x = cos @ coeff
    vel = sin @ (-(omega * k)[:, None] * coeff)
    return x, vel


def kinetic_integrals(coeff, beta, masses):
    """Exact int (V-free) kinetic pieces for a cosine series. masses (d,)."""
    k = np.arange(1, coeff.shape[0])
    omega = 2.0 * math.pi / beta
    amp = coeff[1:]
    # int_0^beta xdot_a^2 d tau = sum_k (omega k)^2 c^2 * (beta/2)
    integ = (beta / 2.0) * np.sum((omega * k)[:, None] ** 2 * amp**2, axis=0)
    b_int = float(np.sum(masses * integ))
    kinetic = 0.5 * b_int
    return kinetic, b_int


def _unique_fold(x):
    """Geometries on a uniform grid with x(beta-tau)=x(tau). Return unique rows and multiplicities."""
    nq = x.shape[0]
    half = nq // 2
    idx = np.arange(half + 1)
    mult = np.full(half + 1, 2.0)
    mult[0] = 1.0
    mult[-1] = 1.0
    return x[idx], idx, mult


def _scatter_fold(unique_values, nq):
    """Map values on unique half-grid points back to the full uniform grid."""
    half = nq // 2
    full = np.empty((nq,) + unique_values.shape[1:], dtype=unique_values.dtype)
    full[: half + 1] = unique_values
    # point j and nq-j, j=1..half-1
    if half > 1:
        full[half + 1 :] = unique_values[half - 1 : 0 : -1]
    return full


def galerkin(coeff, beta, masses, pes, counter, nq, want_jacobian):
    """Residual of dS/dc and, optionally, the Jacobian. pes(x, deriv) -> e, g, h."""
    k = np.arange(coeff.shape[0])
    omega = 2.0 * math.pi / beta
    tau = np.arange(nq) * beta / nq
    x, _ = cosine_path(coeff, beta, tau)
    uniq, idx, mult = _unique_fold(x)
    deriv = 2 if want_jacobian else 1
    e_u, g_u, h_u = pes(uniq, deriv)
    counter.add(uniq.shape[0], deriv)
    e = _scatter_fold(e_u, nq)
    g = _scatter_fold(g_u, nq)
    weight = beta / nq
    # dS/dc_{k a} = m_a (omega k)^2 (beta/2) c_{k a} (k>0) + int g_a cos_k d tau
    cos = np.cos(omega * np.outer(tau, k))
    # trapz: weight * cos^T @ g
    force = weight * (cos.T @ g)
    spring = np.zeros_like(coeff)
    if coeff.shape[0] > 1:
        kk = k[1:]
        spring[1:] = (
            masses[None, :] * (omega * kk)[:, None] ** 2 * (beta / 2.0) * coeff[1:]
        )
    residual = spring + force
    jac = None
    if want_jacobian:
        h = _scatter_fold(h_u, nq)
        # int H_ab cos_k cos_l
        # shape (K, K, d, d)
        # contract grid first
        left = cos * weight
        # temp[k, n, b] intermediate via einsum
        # jac[k,a,l,b] = spring + sum_n left[n,k] * h[n,a,b] * cos[n,l]
        mixed = np.einsum("nk,nab,nl->kalb", left, h, cos, optimize=True)
        jac = mixed.reshape(coeff.size, coeff.size)
        eye_k = np.arange(1, coeff.shape[0])
        d = coeff.shape[1]
        for kk_i in eye_k:
            for a in range(d):
                p = kk_i * d + a
                jac[p, p] += masses[a] * (omega * kk_i) ** 2 * (beta / 2.0)
    return residual, jac, e, g


def rigid_generators(coeff, beta, masses, nq):
    """Orthonormal generators of translations and rotations in coefficient space."""
    d = coeff.shape[1]
    if d % 3 != 0:
        return np.zeros((coeff.size, 0))
    nat = d // 3
    m_atom = masses.reshape(nat, 3)[:, 0]
    kcount = coeff.shape[0]
    tau = np.arange(nq) * beta / nq
    x, _ = cosine_path(coeff, beta, tau)
    # translations: constant shift of one Cartesian axis, all atoms
    gens = []
    for axis in range(3):
        g = np.zeros((kcount, d))
        g[0, axis::3] = 1.0
        gens.append(g.reshape(-1))
    # rotations about the path's centroid frame, projected on cosines
    omega = 2.0 * math.pi / beta
    com = np.average(x.reshape(nq, nat, 3), axis=1, weights=m_atom)
    rel = x.reshape(nq, nat, 3) - com[:, None, :]
    axes = np.eye(3)
    k = np.arange(kcount)
    cos = np.cos(omega * np.outer(tau, k))
    weight = np.full(nq, beta / nq)
    weight[0] *= 1  # trapezoid already uniform on the periodic grid
    for axis in range(3):
        disp = np.cross(axes[axis], rel).reshape(nq, d)
        # cosine coefficients of disp: (2/beta) int for k>0, (1/beta) int for k=0
        proj = (weight[:, None] * cos).T @ disp
        proj[0] /= beta
        proj[1:] *= 2.0 / beta
        gens.append(proj.reshape(-1))
    a = np.column_stack(gens)
    # mass-weight the coefficient metric? The Newton variables are Cartesian
    # coefficients and the Jacobian is d^2 S / dc dc, whose kernel is these
    # generators. Orthonormalize in the Euclidean coefficient metric used by
    # the bordered solve; a non-orthonormal Q is fine after QR.
    q, r = np.linalg.qr(a, mode="reduced")
    return q[:, : numerical_rank(r, a.shape)]


def newton_solve(coeff, beta, masses, pes, counter, nq, tol, max_iter, cap):
    hist = []
    for it in range(max_iter):
        residual, jac, _, _ = galerkin(coeff, beta, masses, pes, counter, nq, True)
        # mass-weighted residual, the stationarity measure used by the bead code
        mw = residual / np.sqrt(masses)[None, :]
        gmax = float(np.max(np.abs(mw)))
        hist.append({"iter": it, "residual": gmax})
        if gmax < tol:
            break
        if it > 2 and gmax > 0.99 * hist[-2]["residual"]:
            break
        q = rigid_generators(coeff, beta, masses, nq)
        n = jac.shape[0]
        nr = q.shape[1]
        rhs = np.concatenate([-residual.reshape(-1), np.zeros(nr)])
        bordered = np.zeros((n + nr, n + nr))
        bordered[:n, :n] = 0.5 * (jac + jac.T)
        if nr:
            bordered[:n, n:] = q
            bordered[n:, :n] = q.T
        step = np.linalg.solve(bordered, rhs)[:n]
        # reject the component along the rigid generators
        if nr:
            step = step - q @ (q.T @ step)
        step = step.reshape(coeff.shape)
        peak = float(np.max(np.abs(step)))
        if peak > cap:
            step *= cap / peak
        scale = 1.0
        accepted = False
        base = gmax
        _, b_now = kinetic_integrals(coeff, beta, masses)
        for _ in range(12):
            trial = coeff + scale * step
            r_try, _, _, _ = galerkin(trial, beta, masses, pes, counter, nq, False)
            g_try = float(np.max(np.abs(r_try / np.sqrt(masses)[None, :])))
            _, b_try = kinetic_integrals(trial, beta, masses)
            # The collapsed saddle has zero residual. Refuse a step that
            # falls back onto it once the orbit has a finite length.
            collapsed = b_now > 1e-4 and b_try < 0.25 * b_now
            if g_try < base and not collapsed:
                coeff = trial
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            hist.append({"iter": it, "line_search": "rejected", "residual": gmax})
            break
    return coeff, hist


def _eckart_basis(x, masses):
    """x (d,), masses (d,). Returns Q (d, rank), log det I, eigenvalues of I."""
    nat = x.size // 3
    xr = x.reshape(nat, 3)
    m = masses.reshape(nat, 3)[:, 0]
    com = np.sum(m[:, None] * xr, axis=0) / np.sum(m)
    r = xr - com
    inertia = np.einsum("a,ai,aj->ij", m, r, r)
    inertia = np.eye(3) * np.trace(inertia) - inertia
    ieval, ivec = np.linalg.eigh(0.5 * (inertia + inertia.T))
    directions = np.zeros((x.size, 6))
    root = np.sqrt(m)
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1.0
        directions[:, k] = (root[:, None] * e).reshape(-1)
        directions[:, 3 + k] = (root[:, None] * np.cross(ivec[:, k], r)).reshape(-1)
    norms = np.linalg.norm(directions, axis=0)
    # A rotation about the axis of a linear molecule has norm at rounding level.
    keep = norms > max(directions.shape) * np.finfo(np.float64).eps * norms.max()
    directions = directions[:, keep] / norms[keep]
    q, rr = np.linalg.qr(directions, mode="reduced")
    rank = numerical_rank(rr, directions.shape)
    log_i = (
        float(np.sum(np.log(np.abs(ieval[ieval > 0])))) if np.any(ieval > 0) else 0.0
    )
    return q[:, :rank], log_i, ieval


def ts_terms(x_ts, h_ts, masses, beta):
    q, log_i, _ = _eckart_basis(x_ts, masses)
    inv = 1.0 / np.sqrt(masses)
    hw = inv[:, None] * h_ts * inv[None, :]
    if q.shape[1]:
        p = np.eye(hw.shape[0]) - q @ q.T
        hw = p @ hw @ p
    ev = np.linalg.eigvalsh(0.5 * (hw + hw.T))
    # the rank projection produces exact zeros; drop the smallest |ev| of that count
    order = np.argsort(np.abs(ev))
    n_ext = q.shape[1]
    vib = np.delete(ev, order[:n_ext])
    vib = np.sort(vib)
    # imaginary mode is the most negative remaining
    stable = vib[1:]
    freqs = np.sqrt(np.abs(stable))
    log_2sinh = float(np.sum(np.log(2.0 * np.sinh(0.5 * beta * freqs))))
    return {
        "log_det_I": log_i,
        "log_2sinh": log_2sinh,
        "unstable": float(vib[0]),
        "n_external": n_ext,
    }


def fluctuation_samples(coeff, beta, masses, pes, counter, nq, grid=None):
    """Mass-weighted Hessians W and geometries x on the nq-image Hill grid.

    With ``grid`` (a FluctuationGrid of the same orbit) the images already
    sampled on a coarser nested grid are reused.
    """
    if grid is not None:
        w, x, _ = grid.samples(nq)
        return w, x
    tau = np.arange(nq) * beta / nq
    x, _ = cosine_path(coeff, beta, tau)
    uniq, _, _ = _unique_fold(x)
    _, _, h_u = pes(uniq, 2)
    counter.add(uniq.shape[0], 2)
    h = _scatter_fold(h_u, nq)
    inv = 1.0 / np.sqrt(masses)
    w = inv[None, :, None] * h * inv[None, None, :]
    return w, x


class FluctuationGrid:
    """Hessian samples of one cosine orbit, kept across nested Hill grids.

    Image j of an nq-image grid is tau = j beta / nq, keyed by the reduced
    fraction j / nq, so the images of a grid are reused by every grid whose
    count it divides. ``pes(x, 2)`` supplies energy and Hessian. ``revision()``,
    when given, names the state of ``pes``; a sample taken under an older
    revision is drawn again. Under doubling, j beta / nq is the same double
    for j / nq and 2j / 2nq, so a reused image is the image a fresh
    ``fluctuation_samples`` call would place there, up to the rounding of
    the cosine sum.
    """

    def __init__(self, coeff, beta, masses, pes, counter, revision=None):
        self.coeff = coeff
        self.beta = beta
        self.inv = 1.0 / np.sqrt(masses)
        self.pes = pes
        self.counter = counter
        self.revision = revision
        self._store = {}

    def stamp(self):
        return self.revision() if self.revision is not None else None

    def samples(self, nq):
        """W (nq, d, d), x (nq, d) and the energies (nq,) on the nq-image grid."""
        nq = int(nq)
        half = nq // 2
        keys = []
        for j in range(half + 1):
            g = math.gcd(j, nq)
            keys.append((j // g, nq // g))
        while True:
            mark = self.stamp()
            todo = [
                j
                for j, key in enumerate(keys)
                if key not in self._store or self._store[key][0] != mark
            ]
            if not todo:
                break
            tau = np.asarray(todo, dtype=np.float64) * self.beta / nq
            x_new, _ = cosine_path(self.coeff, self.beta, tau)
            e_new, _, h_new = self.pes(x_new, 2)
            self.counter.add(len(todo), 2)
            after = self.stamp()
            for i, j in enumerate(todo):
                self._store[keys[j]] = (after, x_new[i], float(e_new[i]), h_new[i])
        x_u = np.array([self._store[key][1] for key in keys])
        e_u = np.array([self._store[key][2] for key in keys])
        h_u = np.array([self._store[key][3] for key in keys])
        h = _scatter_fold(h_u, nq)
        w = self.inv[None, :, None] * h * self.inv[None, None, :]
        return w, _scatter_fold(x_u, nq), _scatter_fold(e_u, nq)

    @property
    def images(self):
        """Distinct images sampled so far."""
        return len(self._store)


def kappa_of_coefficients(
    coeff,
    beta,
    masses,
    pes,
    counter,
    x_ts,
    e_ts,
    h_ts,
    nq_path,
    nq_hill,
    molecular,
    grid=None,
):
    kinetic, b_int = kinetic_integrals(coeff, beta, masses)
    tau = np.arange(nq_path) * beta / nq_path
    x, _ = cosine_path(coeff, beta, tau)
    uniq, _, mult = _unique_fold(x)
    e_u, _, _ = pes(uniq, 0)
    counter.add(uniq.shape[0], 0)
    # full-grid trapezoid from unique samples
    e = _scatter_fold(e_u, nq_path)
    action = float(np.sum(e - e_ts) * (beta / nq_path) + kinetic)
    phase_log = 0.5 * math.log(2.0 * math.pi * b_int)
    w, x_full = fluctuation_samples(
        coeff, beta, masses, pes, counter, nq_hill, grid=grid
    )
    n_remove = 1
    log_rot = 0.0
    log_ts = 0.0
    if molecular:
        n_remove = 7
        info = ts_terms(x_ts, h_ts, masses, beta)
        log_ts = info["log_2sinh"]
        # orbit-averaged inertia
        nat = masses.size // 3
        m_atom = masses.reshape(nat, 3)[:, 0]
        acc = np.zeros((3, 3))
        for frame in x_full:
            _, _, ieval = _eckart_inertia_only(frame, m_atom)
            acc += ieval
        acc /= x_full.shape[0]
        # rebuild log det from the averaged tensor, not the average of eigenvalues
        i_avg = np.zeros((3, 3))
        for frame in x_full:
            i_avg += _inertia(frame, m_atom)
        i_avg /= x_full.shape[0]
        log_i = float(np.linalg.slogdet(i_avg)[1])
        log_rot = 0.5 * log_i
        _, log_i_ts, _ = _eckart_basis(x_ts, masses)
        log_rot = 0.5 * (log_i - log_i_ts)
    hill = hill_log_ratio(w, beta, n_remove)
    raw = hill["raw"]
    log_k = raw + phase_log + log_rot + (log_ts if molecular else 0.0) - action
    return {
        "kappa": float(math.exp(log_k)),
        "log_kappa": float(log_k),
        "raw": raw,
        "phase_log": phase_log,
        "action": action,
        "log_rot_ratio": log_rot,
        "log_2sinh": log_ts if molecular else 0.0,
        "b_int": b_int,
        "hill_modes": hill["modes"],
        "n_negative_kept": hill["n_negative_kept"],
        "hill": hill,
    }


def _inertia(frame, m_atom):
    nat = m_atom.size
    xr = frame.reshape(nat, 3)
    com = np.sum(m_atom[:, None] * xr, axis=0) / np.sum(m_atom)
    r = xr - com
    inertia = np.einsum("a,ai,aj->ij", m_atom, r, r)
    return np.eye(3) * np.trace(inertia) - inertia


def _eckart_inertia_only(frame, m_atom):
    inertia = _inertia(frame, m_atom)
    ev = np.linalg.eigvalsh(0.5 * (inertia + inertia.T))
    return None, None, ev


def initial_coefficients(x_ts, mode, masses, beta, amplitude, k_max):
    """TS plus a mass-weighted imaginary-mode cosine of the given amplitude."""
    # `mode` is a Cartesian displacement already normalized by the caller
    coeff = np.zeros((k_max, x_ts.size))
    coeff[0] = x_ts
    if k_max > 1:
        coeff[1] = amplitude * mode
    return coeff


def imaginary_mode(h_ts, masses):
    inv = 1.0 / np.sqrt(masses)
    hw = inv[:, None] * h_ts * inv[None, :]
    ev, vec = np.linalg.eigh(0.5 * (hw + hw.T))
    # most negative mass-weighted curvature, back to Cartesian
    cart = vec[:, 0] * inv
    cart /= np.linalg.norm(cart)
    return cart, float(ev[0])


def hill_ladder(
    score,
    k_cosines,
    kappa_tol,
    fluctuation_samples=None,
    max_fluctuation_samples=None,
    stamp=None,
    sections=False,
):
    """ln kappa of one orbit with the Hill image count chosen for ``kappa_tol``.

    ``fluctuation_samples=None`` runs the Richardson ladder of quadrature.py
    from the first rung that samples the K cosines. An integer keeps that
    fixed image count, as before the ladder, and reports no error estimate.

    ``sections=True`` takes ``score(n, modes)`` and picks the Hill section of
    each rung with ``section_ladder``, so the section stops growing with N
    once it has converged. ``kappa_tol`` is then split evenly between the
    image count and the section, and ``error_estimate`` is the sum of the
    image estimate and the section estimate of the last rung. ``modes=None``
    is the section N // 4, which the fixed count keeps.
    """
    if fluctuation_samples is not None:
        if sections:
            return fixed_count(lambda n: score(n, None), fluctuation_samples)
        return fixed_count(score, fluctuation_samples)
    if not sections:
        return richardson_ladder(
            score,
            start_count(k_cosines),
            kappa_tol,
            max_samples=max_fluctuation_samples,
            stamp=stamp,
        )
    half = 0.5 * float(kappa_tol)
    first = section_start(k_cosines)

    def by_section(n):
        section = section_ladder(lambda m: score(n, m), first, n // 4, half)
        return {
            **section["result"],
            "log_kappa": section["log_kappa"],
            "section": _ladder_record(section),
        }

    ladder = richardson_ladder(
        by_section,
        start_count(k_cosines),
        half,
        max_samples=max_fluctuation_samples,
        stamp=stamp,
    )
    section = ladder["result"]["section"]
    image = ladder["error_estimate"]
    # An unconverged section is N // 4, whose error the image ladder sees.
    extra = section["error_estimate"] or 0.0
    ladder["image_error"] = image
    ladder["section_error"] = section["error_estimate"]
    ladder["hill_modes"] = section["modes"]
    ladder["error_estimate"] = None if image is None else image + extra
    ladder["tolerance"] = float(kappa_tol)
    return ladder


def _ladder_record(ladder):
    return {key: value for key, value in ladder.items() if key != "result"}


def solve_instanton(
    pes,
    x_ts,
    e_ts,
    h_ts,
    masses,
    temperature,
    k_max,
    nq_factor=4,
    tol=1e-9,
    molecular=False,
    kb=KB_DEFAULT,
    cap=0.15,
    max_iter=12,
    coeff0=None,
    kappa_tol=1e-6,
    fluctuation_samples=None,
    max_fluctuation_samples=None,
):
    """Cosine instanton and kappa, K = 2, 4, ... up to k_max.

    ``kappa_tol`` is the relative accuracy asked of kappa. It stops the K
    ladder and is the tolerance of the Hill image ladder at each K.
    ``fluctuation_samples`` fixes the Hill image count instead.
    """
    beta = 1.0 / (kb * temperature)
    counter = CallCounter()
    mode, curv = imaginary_mode(h_ts, masses)
    history = []
    kappa_prev = None
    if coeff0 is not None:
        coeff = np.asarray(coeff0, dtype=np.float64).copy()
        amp = float("nan")
        k = coeff.shape[0]
    else:
        # The collapsed saddle is also stationary. Bracket the cosine amplitude
        # where the residual along the unstable mode changes sign.
        nq0 = max(16, nq_factor * 2)
        grid = (
            0.02,
            0.05,
            0.1,
            0.15,
            0.2,
            0.3,
            0.45,
            0.7,
            1.0,
            1.4,
            2.0,
            2.8,
            3.6,
            4.5,
            6.0,
        )
        along = []
        for amp_i in grid:
            c = initial_coefficients(x_ts, mode, masses, beta, amp_i, 2)
            r, _, _, _ = galerkin(c, beta, masses, pes, counter, nq0, False)
            along.append(float(np.dot(r[1], mode)))
        bracket = None
        for i in range(len(grid) - 1):
            if along[i] == 0.0 or along[i] * along[i + 1] < 0.0:
                bracket = (grid[i], grid[i + 1], along[i], along[i + 1])
                break
        if bracket is None:
            amp = grid[int(np.argmin(np.abs(along)))]
        else:
            lo, hi, flo, fhi = bracket
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                c = initial_coefficients(x_ts, mode, masses, beta, mid, 2)
                r, _, _, _ = galerkin(c, beta, masses, pes, counter, nq0, False)
                fm = float(np.dot(r[1], mode))
                if flo * fm <= 0.0:
                    hi = mid
                else:
                    lo, flo = mid, fm
            amp = 0.5 * (lo + hi)
        coeff = initial_coefficients(x_ts, mode, masses, beta, amp, 2)
        k = 2
    best = (amp, amp, coeff)
    while k <= k_max:
        nq = max(32, nq_factor * k)
        # nq even
        nq += nq % 2
        coeff_k = np.zeros((k, masses.size))
        coeff_k[: coeff.shape[0]] = coeff
        coeff_k, hist = newton_solve(
            coeff_k, beta, masses, pes, counter, nq, tol, max_iter, cap
        )
        grid = FluctuationGrid(coeff_k, beta, masses, pes, counter)

        def score(nq_hill, coeff_k=coeff_k, nq=nq, grid=grid):
            return kappa_of_coefficients(
                coeff_k,
                beta,
                masses,
                pes,
                counter,
                x_ts,
                e_ts,
                h_ts,
                nq,
                nq_hill,
                molecular,
                grid=grid,
            )

        ladder = hill_ladder(
            score,
            k,
            kappa_tol,
            fluctuation_samples,
            max_fluctuation_samples,
        )
        kap = ladder["result"]
        log_kappa = float(ladder["log_kappa"])
        kappa = float(math.exp(log_kappa))
        rel = None if kappa_prev is None else abs(kappa - kappa_prev) / abs(kappa)
        history.append(
            {
                "modes": k,
                "residual": hist[-1]["residual"] if hist else None,
                "kappa": kappa,
                "log_kappa": log_kappa,
                "relative_change": rel,
                "hill_modes": kap["hill_modes"],
                "n_negative_kept": kap["n_negative_kept"],
                "fluctuation_samples": ladder["fluctuation_samples"],
                "fluctuation_error": ladder["error_estimate"],
                "fluctuation": _ladder_record(ladder),
                "iterations": hist,
            }
        )
        coeff = coeff_k
        kappa_prev = kappa
        if (
            rel is not None
            and rel < kappa_tol
            and hist
            and hist[-1]["residual"] < 1e-8
            and k >= 8
        ):
            break
        k += 2
    return {
        "coefficients": coeff,
        "kappa": history[-1]["kappa"],
        "log_kappa": history[-1]["log_kappa"],
        "fluctuation_samples": history[-1]["fluctuation_samples"],
        "fluctuation_error": history[-1]["fluctuation_error"],
        "history": history,
        "calls": counter.as_dict(),
        "beta": beta,
        "temperature": temperature,
        "curvature": curv,
        "start_amplitude": best[1],
    }
