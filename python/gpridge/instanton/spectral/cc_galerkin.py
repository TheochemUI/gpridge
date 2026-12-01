"""Dealiased half-period Galerkin projection for a cosine instanton.

The orbit is x(theta) = sum_{k=0}^{K-1} c_k cos(k theta), theta = 2 pi tau / beta.
The projected gradient of the action is integrated on Clenshaw-Curtis nodes of
the half-period, theta_j = pi j / M, with M = 2 (K-1). Those nodes resolve
cosines through degree 2(K-1), so a quadratic product of the path does not
alias into modes k < K. Endpoint weights are half the interior weights, which
is the discrete cosine orthogonality on this grid.
"""

import math

import numpy as np


def cc_grid(M, beta):
    """Return theta, tau, and full-period quadrature weights on the half-period."""
    M = int(M)
    if M < 2:
        raise ValueError("M")
    theta = np.pi * np.arange(M + 1) / M
    tau = beta * theta / (2.0 * math.pi)
    w = np.full(M + 1, beta / M)
    w[0] *= 0.5
    w[-1] *= 0.5
    return theta, tau, w


def dealias_M(k_count):
    """Resolve products of modes k,l < k_count. Their degree is at most 2(k_count-1)."""
    return 2 * int(k_count)


def cosine_at(coeff, theta):
    k = np.arange(coeff.shape[0])
    return np.cos(np.outer(theta, k)) @ coeff


def project_force(samples, theta, weights, k_count):
    """Cosine coefficients of a half-period sample, as a full-period integral.

    samples: (M+1, d). Returns (k_count, d), equal to int_0^beta f cos(k theta) d tau.
    """
    k = np.arange(k_count)
    cos = np.cos(np.outer(theta, k))
    return (weights[:, None] * cos).T @ samples


def galerkin_cc(coeff, beta, masses, pes, counter, want_jacobian, M=None):
    """Residual dS/dc and, optionally, the Jacobian. pes(x, deriv) -> e, g, h."""
    k_count, d = coeff.shape
    if M is None:
        M = dealias_M(k_count)
    theta, tau, weights = cc_grid(M, beta)
    x = cosine_at(coeff, theta)
    deriv = 2 if want_jacobian else 1
    e, g, h = pes(x, deriv)
    counter.add(x.shape[0], deriv)
    omega = 2.0 * math.pi / beta
    k = np.arange(k_count)
    force = project_force(g, theta, weights, k_count)
    spring = np.zeros_like(coeff)
    if k_count > 1:
        kk = k[1:]
        spring[1:] = (
            masses[None, :] * (omega * kk)[:, None] ** 2 * (beta / 2.0) * coeff[1:]
        )
    residual = spring + force
    jac = None
    if want_jacobian:
        cos = np.cos(np.outer(theta, k))
        left = weights[:, None] * cos
        mixed = np.einsum("nk,nab,nl->kalb", left, h, cos, optimize=True)
        jac = mixed.reshape(coeff.size, coeff.size)
        for kk_i in range(1, k_count):
            for a in range(d):
                p = kk_i * d + a
                jac[p, p] += masses[a] * (omega * kk_i) ** 2 * (beta / 2.0)
    return residual, jac, e, weights


def potential_integral(coeff, beta, pes, counter, e_ts, M):
    """int (V-Vts) d tau on the half-period grid. Energies only."""
    theta, _, weights = cc_grid(M, beta)
    x = cosine_at(coeff, theta)
    energy, _, _ = pes(x, 0)
    counter.add(x.shape[0], 0)
    return float(np.sum(weights * (energy - e_ts)))


def action_from_energies(energy, weights, e_ts, kinetic):
    """Spectral integral of V plus the exact cosine kinetic energy."""
    return float(np.sum(weights * (energy - e_ts)) + kinetic)


def rigid_generators_cc(coeff, beta, masses, M=None):
    """Translations and rotations, projected with the same half-period quadrature."""
    d = coeff.shape[1]
    if d % 3 != 0:
        return np.zeros((coeff.size, 0))
    if M is None:
        M = dealias_M(coeff.shape[0])
    nat = d // 3
    m_atom = masses.reshape(nat, 3)[:, 0]
    theta, _, weights = cc_grid(M, beta)
    x = cosine_at(coeff, theta)
    gens = []
    for axis in range(3):
        g = np.zeros_like(coeff)
        g[0, axis::3] = 1.0
        gens.append(g.reshape(-1))
    com = np.average(x.reshape(theta.size, nat, 3), axis=1, weights=m_atom)
    rel = x.reshape(theta.size, nat, 3) - com[:, None, :]
    # Coefficient of a displacement: for k>0, (2/beta) * int f cos; for k=0, (1/beta) * int.
    # project_force returns the integral, so divide by beta/2 or beta.
    for axis in range(3):
        disp = np.cross(np.eye(3)[axis], rel).reshape(theta.size, d)
        integ = project_force(disp, theta, weights, coeff.shape[0])
        integ[0] /= beta
        integ[1:] *= 2.0 / beta
        gens.append(integ.reshape(-1))
    a = np.column_stack(gens)
    q, r = np.linalg.qr(a, mode="reduced")
    return q[:, : numerical_rank(r, a.shape)]


def numerical_rank(r, shape):
    """Pivots of R above max(m, n) ε times the largest, the numpy.linalg.matrix_rank tolerance on the pivots."""
    pivots = np.abs(np.diag(r))
    if not pivots.size:
        return 0
    return int(np.sum(pivots > max(shape) * np.finfo(np.float64).eps * pivots.max()))


def _bordered_step(jac, residual, q, lam):
    """Newton step of (J + λ I), with rigid generators projected out."""
    r = np.asarray(residual, dtype=np.float64).reshape(-1)
    if q.shape[1]:
        r = r - q @ (q.T @ r)
    n = jac.shape[0]
    nr = q.shape[1]
    sym = 0.5 * (jac + jac.T)
    if lam:
        sym = sym + float(lam) * np.eye(n)
    rhs = np.concatenate([-r, np.zeros(nr)])
    bordered = np.zeros((n + nr, n + nr))
    bordered[:n, :n] = sym
    if nr:
        bordered[:n, n:] = q
        bordered[n:, :n] = q.T
    step = np.linalg.solve(bordered, rhs)[:n]
    if nr:
        step = step - q @ (q.T @ step)
    return step


def newton_cc(
    coeff, beta, masses, pes, counter, tol, max_iter, cap, M=None, b_floor=0.0
):
    """Bordered Newton on the cosine coefficients. Returns coeff, history.

    A soft intermolecular Hessian makes J nearly singular and the undamped
    step points along the numerical null space. When that step is not a
    descent direction inside the trust cap, λ I is added until one is.
    """
    hist = []
    if M is None:
        M = dealias_M(coeff.shape[0])
    from .spectral import kinetic_integrals

    sqrt_m = np.sqrt(masses)
    for it in range(max_iter):
        residual, jac, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, True, M)
        q = rigid_generators_cc(coeff, beta, masses, M)
        r = residual.reshape(-1)
        if q.shape[1]:
            r = r - q @ (q.T @ r)
        gmax = float(np.max(np.abs(r.reshape(coeff.shape) / sqrt_m)))
        hist.append({"iter": it, "residual": gmax, "quad_M": int(M)})
        if gmax < tol:
            break
        _, b_now = kinetic_integrals(coeff, beta, masses)

        def consider(step, lam):
            peak = float(np.max(np.abs(step))) if step.size else 0.0
            trial_step = step
            if peak > cap:
                trial_step = step * (cap / peak)
            scale = 1.0
            for _ in range(12):
                trial = coeff + scale * trial_step.reshape(coeff.shape)
                r_try, _, _, _ = galerkin_cc(
                    trial, beta, masses, pes, counter, False, M
                )
                rr = r_try.reshape(-1)
                q_try = rigid_generators_cc(trial, beta, masses, M)
                if q_try.shape[1]:
                    rr = rr - q_try @ (q_try.T @ rr)
                g_try = float(np.max(np.abs(rr.reshape(coeff.shape) / sqrt_m)))
                _, b_try = kinetic_integrals(trial, beta, masses)
                collapsed = (b_floor > 0.0 and b_try < b_floor) or (
                    b_now > 1e-4 and b_try < 0.25 * b_now
                )
                if g_try < gmax and not collapsed:
                    return True, trial, scale, g_try, lam, peak
                scale *= 0.5
            return False, None, 0.0, gmax, lam, peak

        step0 = _bordered_step(jac, r, q, 0.0)
        ok, trial, scale, g_try, lam, peak = consider(step0, 0.0)
        # A huge undamped step lies along the numerical null space. Capping
        # it keeps that direction. Damping is used when that capped step is
        # rejected or barely descends, and only if a damped step does better.
        weak = (not ok) or (peak > 5.0 * cap and g_try > 0.8 * gmax)
        if weak:
            base_lam = max(float(np.max(np.abs(jac))) * 1e-8, 1e-8)
            lam_try = base_lam
            for _ in range(10):
                step = _bordered_step(jac, r, q, lam_try)
                ok_l, trial_l, scale_l, g_l, lam_l, peak_l = consider(step, lam_try)
                if ok_l and (not ok or g_l < g_try):
                    ok, trial, scale, g_try, lam, peak = (
                        ok_l,
                        trial_l,
                        scale_l,
                        g_l,
                        lam_l,
                        peak_l,
                    )
                if ok_l and peak_l <= cap:
                    break
                lam_try *= 10.0
        if not ok:
            hist.append(
                {
                    "iter": it,
                    "line_search": "rejected",
                    "residual": gmax,
                    "lam": lam,
                }
            )
            break
        coeff = trial
        hist[-1]["step_scale"] = scale
        hist[-1]["accepted_residual"] = g_try
        hist[-1]["lam"] = lam
        hist[-1]["step_peak"] = peak
    return coeff, hist


def quadrature_self_check(beta=1.0, M=16):
    """int_0^beta cos(k theta) cos(m theta) d tau equals beta/2 (k=m>0) or beta (k=m=0)."""
    theta, _, weights = cc_grid(M, beta)
    worst = 0.0
    # Products with degree <= M-1 are exact; the Nyquist mode is not.
    for k in range(M):
        for m in range(M):
            if k + m > M - 1:
                continue
            f = np.cos(k * theta) * np.cos(m * theta)
            got = float(np.sum(weights * f))
            if k != m:
                exact = 0.0
            elif k == 0:
                exact = beta
            else:
                exact = beta / 2.0
            worst = max(worst, abs(got - exact))
    return worst
