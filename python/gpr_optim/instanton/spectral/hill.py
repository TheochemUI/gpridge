"""Hill determinant of the instanton fluctuation operator.

The mass-weighted Jacobi operator L = -d^2/dtau^2 + W(tau) is represented in the
Fourier basis truncated at abs(j) <= M. Its primed log-determinant, divided by the
free-particle Matsubara product and completed by the closed sinh tail of the
mean curvature, is the N -> infinity limit of the ring-polymer raw term.
"""

import math
import time

import numpy as np


def _sinh_tail(omega2, beta, modes):
    """sum_{j=M+1}^{inf} 2 log abs((nu_j^2 + omega2) / nu_j^2)."""
    m = int(modes)
    if m < 1:
        raise ValueError("modes")
    nu = 2.0 * math.pi * np.arange(1, m + 1) / beta
    partial = float(np.sum(np.log(np.abs(nu**2 + omega2)) - np.log(nu**2)))
    if omega2 > 0.0:
        arg = 0.5 * beta * math.sqrt(omega2)
        # sinh(arg)/arg = prod_{j=1}^inf (nu_j^2+omega2)/nu_j^2
        full = math.log(math.sinh(arg) / arg)
    elif omega2 < 0.0:
        arg = 0.5 * beta * math.sqrt(-omega2)
        full = math.log(abs(math.sin(arg) / arg))
    else:
        full = 0.0
    return 2.0 * (full - partial)


def _matsubara_pair(n, alpha, gamma):
    """Σ_j 1/((j²+α²)((j-n)²+γ²)), α and γ real and nonzero.

    Derived by residues of π cot(π z): for positive α, γ and integer n,
    π [α (α²-γ²+n²) coth(π γ) + γ (γ²-α²+n²) coth(π α)]
      / {α γ [(α²+γ²+n²)² - 4 α² γ²]}.
    """
    a2, g2, n2 = alpha * alpha, gamma * gamma, n * n
    denom = (a2 + g2 + n2) ** 2 - 4.0 * a2 * g2

    # coth(x) = 1/tanh(x); large arguments saturate at 1
    def coth(x):
        ax = abs(x)
        if ax > 40.0:
            return math.copysign(1.0, x) if x != 0 else 1.0
        t = math.tanh(ax)
        return math.copysign(1.0 / t, x) if x != 0 else 1.0 / t

    num = alpha * (a2 - g2 + n2) * coth(math.pi * gamma) + gamma * (
        g2 - a2 + n2
    ) * coth(math.pi * alpha)
    return math.pi * num / (alpha * gamma * denom)


def coupling_logdet_tail(
    w_hat, omega, rotations, beta, modes, nmax=40, matrix_band=None, j_cut=None
):
    """Second-order correction to log det from the Fourier modes of W.

    log det(I + G δW) = -1/2 Tr (G δW)² + ..., and Tr GδW = 0 because δW has
    zero mean. Pairs of Matsubara indices that are not both inside the retained
    Hill block are absent from that block and from the sinh tail. If
    matrix_band is set, Fourier components with abs(n) larger than that band are
    absent from the matrix entirely, so the whole pair sum is part of the
    correction; otherwise only the exterior pairs are.
    """
    acc = 0.0
    for n in range(1, nmax + 1):
        for sign in (1, -1):
            nn = sign * n
            un = rotations.T @ w_hat[nn % w_hat.shape[0]] @ rotations
            mag2 = np.abs(un) ** 2
            if float(mag2.sum()) < 1e-30:
                continue
            if matrix_band is not None and n > matrix_band:
                # Every pair is missing. Use the closed form where both curvatures
                # are positive and the direct sum otherwise.
                acc += _full_pair_dot(nn, omega, mag2, beta, modes, j_cut)
            else:
                ext = _exterior_matrix(nn, omega, beta, modes, j_cut)
                acc += float(np.sum(mag2 * ext))
    return -0.5 * acc


def _exterior_matrix(n, omega, beta, modes, j_cut):
    """Exterior pair sums for every curvature pair, shape (d, d)."""
    if j_cut is None:
        j_cut = max(4000, 8 * int(modes))
    hi = min(modes, modes + n)
    # For |n| > 2M no pair is interior, and the two ranges must not overlap.
    lo = min(max(-modes, -modes + n), hi + 1)
    js = np.concatenate((np.arange(-j_cut, lo), np.arange(hi + 1, j_cut + 1)))
    nu = (2.0 * math.pi / beta) ** 2
    left = nu * js[:, None] ** 2 + omega[None, :]
    right = nu * (js - n)[:, None] ** 2 + omega[None, :]
    inv_l = np.zeros_like(left)
    inv_r = np.zeros_like(right)
    ok_l = np.abs(left) > 1e-18
    ok_r = np.abs(right) > 1e-18
    inv_l[ok_l] = 1.0 / left[ok_l]
    inv_r[ok_r] = 1.0 / right[ok_r]
    ext = inv_l.T @ inv_r
    fac = (beta / (2.0 * math.pi)) ** 2
    a2 = fac * omega
    n2 = float(n * n)
    J = float(j_cut)
    scale = fac**2
    # Two-ended integral, broadcast over curvature pairs.
    m7 = (
        2.0 * a2[:, None] ** 2
        + 2.0 * a2[None, :] ** 2
        + 2.0 * a2[:, None] * a2[None, :]
        - 6.0 * a2[:, None] * n2
        - 20.0 * a2[None, :] * n2
        + 10.0 * n2 * n2
    ) / 7.0
    ext = ext + scale * (
        2.0 / (3.0 * J**3)
        + (6.0 * n2 - 2.0 * a2[:, None] - 2.0 * a2[None, :]) / (5.0 * J**5)
        + m7 / J**7
    )
    return ext


def _full_pair_dot(n, omega, mag2, beta, modes, j_cut):
    """Weight abs(U)^2 by the full Matsubara sum (no interior removed)."""
    ext = _exterior_matrix(n, omega, beta, modes, j_cut)
    lo = max(-modes, -modes + n)
    hi = min(modes, modes + n)
    if lo <= hi:
        js = np.arange(lo, hi + 1)
        nu = (2.0 * math.pi / beta) ** 2
        left = nu * js[:, None] ** 2 + omega[None, :]
        right = nu * (js - n)[:, None] ** 2 + omega[None, :]
        inv_l = np.zeros_like(left)
        inv_r = np.zeros_like(right)
        ok_l = np.abs(left) > 1e-18
        ok_r = np.abs(right) > 1e-18
        inv_l[ok_l] = 1.0 / left[ok_l]
        inv_r[ok_r] = 1.0 / right[ok_r]
        ext = ext + inv_l.T @ inv_r
    return float(np.sum(mag2 * ext))


def _green_product(js, n, oa, ob, beta):
    den = ((2.0 * math.pi * js / beta) ** 2 + oa) * (
        (2.0 * math.pi * (js - n) / beta) ** 2 + ob
    )
    ok = np.abs(den) > 1e-18
    if not np.any(ok):
        return 0.0
    return float(np.sum(1.0 / den[ok]))


def _exterior_direct(n, oa, ob, beta, modes, j_cut=None):
    """Sum the pair propagator over Matsubara indices outside the Hill block.

    Subtracting an interior sum from the closed form cancels 10 or more digits
    when a curvature is soft, because almost all of the sum sits at low j.
    The exterior is accumulated on its own, and the far tails use the
    dimensionless 1/j^4 .. 1/j^10 expansion integrated from a cutoff.
    """
    hi = min(modes, modes + n)
    # For |n| > 2M no pair is interior, and the two ranges must not overlap.
    lo = min(max(-modes, -modes + n), hi + 1)
    # Near shell, direct. Beyond j_cut the integrand is the asymptotic series.
    if j_cut is None:
        j_cut = max(4000, 8 * modes)
    left = np.arange(-j_cut, lo)
    right = np.arange(hi + 1, j_cut + 1)
    acc = 0.0
    if left.size:
        acc += _green_product(left, n, oa, ob, beta)
    if right.size:
        acc += _green_product(right, n, oa, ob, beta)
    # Two-ended integral of the large-j expansion, the same series SymPy reduces
    # to 2/(3J^3) + (6n^2 - 2α^2 - 2γ^2)/(5J^5) + O(1/J^7). Odd powers cancel.
    scale = (beta / (2.0 * math.pi)) ** 4
    a2 = (beta / (2.0 * math.pi)) ** 2 * oa
    g2 = (beta / (2.0 * math.pi)) ** 2 * ob
    n2 = float(n * n)
    J = float(j_cut)
    m7 = (
        2.0 * a2 * a2
        + 2.0 * g2 * g2
        + 2.0 * a2 * g2
        - 6.0 * a2 * n2
        - 20.0 * g2 * n2
        + 10.0 * n2 * n2
    ) / 7.0
    acc += scale * (
        2.0 / (3.0 * J**3)
        + (6.0 * n2 - 2.0 * a2 - 2.0 * g2) / (5.0 * J**5)
        + m7 / (J**7)
    )
    return acc


def _pair_sums(n, oa, ob, alpha2, gamma2, beta, modes, j_cut=None):
    """Physical-unit full Matsubara sum, and minus the interior sum.

    Returns (full, -interior) so full+interior is the exterior sum. The
    exterior is summed directly; the interior is the block abs(j)<=M, abs(j-n)<=M.
    """
    lo = max(-modes, -modes + n)
    hi = min(modes, modes + n)
    interior = 0.0
    if lo <= hi:
        interior = _green_product(np.arange(lo, hi + 1), n, oa, ob, beta)
    exterior = _exterior_direct(n, oa, ob, beta, modes, j_cut=j_cut)
    return exterior + interior, -interior


def _matsubara_pair_negative(n, alpha, gamma):
    """Same sum with α² → -α², γ² → -γ², α,γ>0, via cot continuation."""
    # Replace coth(π α) by the continuation. Use complex coth through the positive formula
    # with pure imaginary arguments: coth(i y) = -i cot(y).
    a, g, n2 = alpha, gamma, n * n

    # numerator: a ( -a² - (-g²) + n² ) * coth(i π g) + ...
    # α_old = i a, γ_old = i g
    # Use the algebraic expression with coth(i π a) = -i cot(π a)
    def cot(y):
        # stable cot
        s = math.sin(y)
        c = math.cos(y)
        if abs(s) < 1e-14:
            return math.copysign(1e14, c if c != 0 else 1.0)
        return c / s

    # From the positive formula with α→ia, γ→ig, then take the real value.
    ia, ig = 1j * a, 1j * g
    a2, g2 = ia * ia, ig * ig
    num = ia * (a2 - g2 + n2) * (-1j * cot(math.pi * g)) + ig * (g2 - a2 + n2) * (
        -1j * cot(math.pi * a)
    )
    denom = ia * ig * ((a2 + g2 + n2) ** 2 - 4.0 * a2 * g2)
    return math.pi * (num / denom).real


def _mode_slices(d, k):
    """Column slice of cosine (and sine, if k>0) blocks in the real basis."""
    if k == 0:
        return slice(0, d), None
    base = d + (k - 1) * 2 * d
    return slice(base, base + d), slice(base + d, base + 2 * d)


def _real_hill_matrix(w_hat, beta, modes, band):
    """Real symmetric Hill matrix in the cosine/sine basis, Fourier band ``band``.

    Ordering is c_0, then (c_k, s_k) for k = 1..M. The kinetic term is diagonal.
    Couplings are the real and imaginary parts of W_n for abs(n)<=band:
    (c_j, W c_k) = Re W_{j-k} + Re W_{j+k},
    (s_j, W s_k) = Re W_{j-k} - Re W_{j+k},
    (c_j, W s_k) = Im W_{j-k} - Im W_{j+k},
    with the k = 0 row carrying an extra √2.
    """
    nq, d, _ = w_hat.shape
    modes = int(modes)
    band = int(band)
    n = d * (2 * modes + 1)
    A = np.zeros((n, n))
    eye = np.eye(d)
    zero = np.zeros((d, d))

    def coeff(n_mode, part):
        if abs(n_mode) > band:
            return zero
        block = w_hat[n_mode % nq]
        return np.real(block) if part == "re" else np.imag(block)

    for k in range(modes + 1):
        nu2 = (2.0 * math.pi * k / beta) ** 2
        sc, ss = _mode_slices(d, k)
        A[sc, sc] += nu2 * eye + coeff(0, "re")
        if k == 0:
            continue
        A[ss, ss] += nu2 * eye + coeff(0, "re")
        A[sc, sc] += coeff(2 * k, "re")
        A[ss, ss] -= coeff(2 * k, "re")
        A[sc, ss] -= coeff(2 * k, "im")
        A[ss, sc] -= coeff(2 * k, "im")
        if k <= band:
            rc, ic = coeff(k, "re"), coeff(k, "im")
            A[slice(0, d), sc] += math.sqrt(2.0) * rc
            A[sc, slice(0, d)] += math.sqrt(2.0) * rc
            A[slice(0, d), ss] -= math.sqrt(2.0) * ic
            A[ss, slice(0, d)] -= math.sqrt(2.0) * ic
    for j in range(1, modes + 1):
        k_hi = min(modes, j + band)
        for k in range(j + 1, k_hi + 1):
            C = coeff(j - k, "re") + coeff(j + k, "re")
            S = coeff(j - k, "re") - coeff(j + k, "re")
            Mjs = coeff(j - k, "im") - coeff(j + k, "im")
            Mkj = coeff(k - j, "im") - coeff(k + j, "im")
            jc, js = _mode_slices(d, j)
            kc, ks = _mode_slices(d, k)
            A[jc, kc] += C
            A[kc, jc] += C.T
            A[js, ks] += S
            A[ks, js] += S.T
            A[jc, ks] += Mjs
            A[ks, jc] += Mjs.T
            A[kc, js] += Mkj
            A[js, kc] += Mkj.T
    return 0.5 * (A + A.T)


def _parity_indices(d, modes):
    """Rows of the cosine blocks (c_0, c_1, ...) and of the sine blocks (s_1, ...)."""
    cos = [np.arange(d)]
    sin = []
    for k in range(1, int(modes) + 1):
        sc, ss = _mode_slices(d, k)
        cos.append(np.arange(sc.start, sc.stop))
        sin.append(np.arange(ss.start, ss.stop))
    return np.concatenate(cos), np.concatenate(sin)


def _is_even(w):
    """W(tau_k) == W(tau_{-k}) exactly, as on the folded grid of a cosine orbit."""
    nq = w.shape[0]
    return bool(np.array_equal(w, w[(-np.arange(nq)) % nq]))


def _primed_from_eigh(lam, n_remove):
    order = np.argsort(np.abs(lam))
    dropped = lam[order[:n_remove]]
    kept = lam[order[n_remove:]]
    return (
        float(np.sum(np.log(np.abs(kept)))),
        int(np.sum(kept < 0.0)),
        [float(v) for v in dropped],
    )


def _high_mode_bandwidth(band, d):
    """Scalar lower bandwidth of the real basis when Fourier modes couple out to ``band``."""
    return (band + 1) * 2 * d - 1


def _primed_logdet_schur(w_hat, beta, modes, band, n_remove, core):
    """Banded Cholesky of the high modes plus the low-mode Schur complement.

    High cosine/sine blocks are eliminated by a banded Cholesky (dpbtrf). The
    Schur complement on modes k≤core is dense and holds the zero modes, which
    are dropped by magnitude. log det' = log det(high) + log det'(Schur).
    """
    from scipy.linalg.lapack import dpbtrf, dpbtrs

    d = w_hat.shape[1]
    A = _real_hill_matrix(w_hat, beta, modes, band)
    n_low = d * (2 * core + 1)
    low = A[:n_low, :n_low]
    border = A[n_low:, :n_low]
    high = A[n_low:, n_low:]
    nh = high.shape[0]
    kd = min(_high_mode_bandwidth(band, d), nh - 1)
    ab = np.zeros((kd + 1, nh))
    for j in range(nh):
        i1 = min(nh, j + kd + 1)
        ab[: i1 - j, j] = high[j:i1, j]
    factor, info = dpbtrf(ab, lower=1)
    if info != 0:
        raise RuntimeError("high-mode block is not positive definite")
    log_high = 2.0 * float(np.sum(np.log(factor[0])))
    solved, info_s = dpbtrs(factor, border, lower=1)
    if info_s != 0:
        raise RuntimeError("high-mode solve failed")
    schur = low - border.T @ solved
    schur = 0.5 * (schur + schur.T)
    lam = np.linalg.eigvalsh(schur)
    log_s, n_neg, dropped = _primed_from_eigh(lam, n_remove)
    return log_high + log_s, n_neg, dropped


def third_order_logdet_tail(w_hat, omega, rotations, beta, modes, nmax=8, j_margin=80):
    """(1/3) Tr_ext (G δW)^3, the exterior third-order piece of log det(I+G δW).

    Diagrams with every Matsubara index inside abs(j)<=M are already in the
    numerical Hill determinant. This adds the diagrams with at least one
    index outside that block. Channels with abs(nu^2+omega) below 1e-18 are omitted,
    the same rule as the second-order sum.
    """
    nq, d, _ = w_hat.shape
    modes = int(modes)
    nmax = int(nmax)
    jmax = max(modes + int(j_margin), 2 * nmax + 2)
    ut = {}
    for n in range(-2 * nmax, 2 * nmax + 1):
        if n == 0:
            continue
        ut[n] = rotations.T @ w_hat[n % nq] @ rotations
    ns = [n for n in range(-nmax, nmax + 1) if n != 0]
    nu = (2.0 * math.pi / beta) ** 2
    green = {}
    for j in range(-jmax, jmax + 1):
        den = nu * j * j + omega
        g = np.zeros(d)
        ok = np.abs(den) > 1e-18
        g[ok] = 1.0 / den[ok]
        green[j] = g
    acc = 0.0
    for j in range(-jmax, jmax + 1):
        gj = green[j]
        for n in ns:
            jn = j - n
            gnj = green.get(jn)
            if gnj is None:
                continue
            left = gj[:, None] * ut[n] * gnj[None, :]
            for m in ns:
                jp = jn - m
                gp = green.get(jp)
                if gp is None:
                    continue
                if max(abs(j), abs(jn), abs(jp)) <= modes:
                    continue
                p = -(n + m)
                if p == 0 or p not in ut:
                    continue
                acc += float(np.real(np.sum((left @ (ut[m] * gp[None, :])) * ut[p].T)))
    return acc / 3.0


def hill_log_ratio(
    w_samples,
    beta,
    n_remove,
    remove=None,
    modes=None,
    coupling_tail=True,
    matrix_band=None,
    core=None,
    force_dense=False,
    parity=None,
):
    """log(det' L / det' L_free) including the mean-curvature tail.

    w_samples: (nq, d, d) samples of the mass-weighted Hessian on a uniform
    periodic grid. n_remove zero modes are dropped by discarding the n_remove
    eigenvalues of smallest magnitude when ``remove`` is None, or by an exact
    bordered projection when ``remove`` is an orthonormal basis of that kernel,
    shape (n_basis * d, n_remove), in the same Fourier ordering.

    When the samples are even, W(tau) = W(beta - tau) as on a cosine orbit,
    every Fourier coefficient of W is real and no cosine couples to a sine,
    so the dense section is two eigenproblems of about half the dimension.
    ``parity=None`` takes that split when the samples are exactly even,
    ``parity=False`` never.
    """
    w = np.asarray(w_samples, dtype=np.float64)
    nq, d, _ = w.shape
    # Highest Fourier index retained in the matrix. Couplings j-k need |n|<=2M.
    if modes is None:
        modes = nq // 4
    modes = int(modes)
    if modes < 2 or 2 * modes >= nq:
        raise ValueError("quadrature grid is too coarse for a Hill section")
    w_hat = np.fft.fft(w, axis=0) / nq
    idx = np.arange(-modes, modes + 1)
    nu2 = (2.0 * math.pi * idx / beta) ** 2
    # Dense real eigensolve below this dimension; above it the high modes are
    # a banded Cholesky and only the low-mode Schur complement is diagonalised.
    n_real = d * (2 * modes + 1)
    # A banded Schur complement is not a nested truncation of the dense
    # section, so a cutoff study that has to compare successive sections
    # keeps the dense matrix.
    use_schur = (not force_dense) and remove is None and n_real >= 7000
    band = 2 * modes if matrix_band is None else int(matrix_band)
    if use_schur and matrix_band is None:
        band = min(48, modes)
    t0 = time.perf_counter()
    solver = "real-eigh"
    if remove is not None:
        hill = np.zeros((idx.size, d, idx.size, d), dtype=np.complex128)
        for a, ja in enumerate(idx):
            hill[a, :, a, :] += nu2[a] * np.eye(d)
            for b, jb in enumerate(idx):
                hill[a, :, b, :] += w_hat[(ja - jb) % nq]
        mat = hill.reshape(idx.size * d, idx.size * d)
        herm = 0.5 * (mat + mat.conj().T)
        q = np.asarray(remove)
        q, _ = np.linalg.qr(q, mode="reduced")
        n_remove = q.shape[1]
        n = herm.shape[0]
        bordered = np.zeros((n + n_remove, n + n_remove), dtype=np.complex128)
        bordered[:n, :n] = herm
        bordered[:n, n:] = q
        bordered[n:, :n] = q.conj().T
        _sign, logabs = np.linalg.slogdet(bordered)
        logdet_inst = float(np.real(logabs))
        n_neg = -1
        drop_abs = []
        solver = "bordered"
        band = 2 * modes
    elif use_schur:
        core_m = int(core) if core is not None else min(36, modes - 2)
        if core_m >= modes:
            raise ValueError("core must be below the mode cutoff")
        logdet_inst, n_neg, drop_abs = _primed_logdet_schur(
            w_hat, beta, modes, band, n_remove, core_m
        )
        solver = "banded-schur"
    elif parity is not False and _is_even(w):
        # The imaginary parts are rounding; dropping them decouples the blocks.
        real = _real_hill_matrix(w_hat.real, beta, modes, band)
        cos, sin = _parity_indices(d, modes)
        lam = np.concatenate(
            (
                np.linalg.eigvalsh(real[np.ix_(cos, cos)]),
                np.linalg.eigvalsh(real[np.ix_(sin, sin)]),
            )
        )
        logdet_inst, n_neg, drop_abs = _primed_from_eigh(lam, n_remove)
        solver = "real-eigh-parity"
    else:
        real = _real_hill_matrix(w_hat, beta, modes, band)
        lam = np.linalg.eigvalsh(real)
        logdet_inst, n_neg, drop_abs = _primed_from_eigh(lam, n_remove)
    det_seconds = time.perf_counter() - t0
    # Free reference: drop the d constant modes (j = 0), keep every direction.
    free = d * float(np.sum(np.log(nu2[nu2 > 0.0])))
    mean = w_hat[0].real
    mean = 0.5 * (mean + mean.T)
    omega, rotations = np.linalg.eigh(mean)
    # A mean curvature at the rounding level of this eigensolve is a zero mode
    # (a translation). Its j = 0 propagator 1/omega would enter every tail
    # pair (j, 0) with |j| > M: the 1e-18 cutoff of the tail sums is absolute,
    # and a rounding residue of 1.3e-18 passes it.
    zero = math.sqrt(np.finfo(np.float64).eps) * float(np.max(np.abs(omega)))
    omega = np.where(np.abs(omega) <= zero, 0.0, omega)
    tail = 0.0
    for om in omega:
        tail += _sinh_tail(float(om), beta, modes)
    coupling = 0.0
    third = 0.0
    t1 = time.perf_counter()
    if coupling_tail:
        # Fourier components omitted from a banded matrix are missing in full,
        # not only on the exterior of |j|≤M.
        kept_band = None if band >= 2 * modes else band
        coupling = coupling_logdet_tail(
            w_hat, omega, rotations, beta, modes, matrix_band=kept_band
        )
        third = third_order_logdet_tail(w_hat, omega, rotations, beta, modes)
        coupling = coupling + third
    tail_seconds = time.perf_counter() - t1
    logdet_inst = logdet_inst + coupling
    log_ratio = logdet_inst - free + tail
    # The free product omits the d constant modes. The instanton product omits
    # only n_remove zero modes, so d-n_remove finite constant-mode eigenvalues
    # remain. Their Matsubara normalisation against beta^2 per omitted free
    # zero supplies this term; it vanishes in one dimension, where d=n_remove.
    raw = -0.5 * log_ratio - (d - n_remove) * math.log(beta)
    return {
        "log_ratio": float(log_ratio),
        "raw": float(raw),
        "modes": int(modes),
        "n_negative_kept": n_neg,
        "dropped_abs": drop_abs,
        "mean_eigenvalues": [float(v) for v in omega],
        "logdet_inst": logdet_inst,
        "tail": float(tail),
        "coupling": float(coupling),
        "third_order": float(third),
        "det_seconds": float(det_seconds),
        "tail_seconds": float(tail_seconds),
        "solver": solver,
        "matrix_band": int(band),
    }
