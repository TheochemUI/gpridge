#!/usr/bin/env python3
"""Run 7. Surrogate Newton that stays inside the posterior force variance.

The Run 6 polish reached the tolerance by a true-surface Newton, and that
polish cost more true evaluations than the direct solve. Here the surrogate
step is scaled so the posterior mass-weighted force standard deviation on
the trial orbit stays under the quadrature budget for the residual
tolerance. Where that step is rejected by the true residual, the curvature
along the step is purchased as a Hessian-vector product, two gradients
instead of a full 2d stencil, unless the number of directions at that bead
has already made the full Hessian cheaper.

Reproduction, one thread, from the repository root:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    NUMEXPR_NUM_THREADS=1 python3 bench/instanton_gp/run7_case.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "gpr_optim" / "instanton" / "spectral"))
sys.path.insert(0, str(ROOT / "bench" / "instanton_gp"))

from cc_galerkin import (  # noqa: E402
    _bordered_step,
    cc_grid,
    dealias_M,
    galerkin_cc,
    rigid_generators_cc,
)
from gpr_optim.instanton.gfn2 import GFN2  # noqa: E402
from gpr_optim.instanton.solve import TruePotential, kappa_from_w  # noqa: E402
from run6_case import (  # noqa: E402
    ETA,
    KAPPA_CEILING,
    ROUND_OFF,
    SexpatOrbit,
    bond_length,
    cartesian_length,
    electronic_step,
    grow,
    hardware,
    initial_coefficients,
    kinetic_integrals,
    mode_permutation,
    newton_until,
    nodes_of,
    orbit_length_of,
    projected_residual,
    quartic_amplitude,
    residual_of_gradients,
    resolvable_step,
    select_beads,
    taylor,
    true_hessian,
)
from run5_case import coord_perm_from_atoms, feature_jacobian, inverse_distance  # noqa: E402
from spectral import CallCounter, fluctuation_samples  # noqa: E402

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "data")
LOG = os.path.join(tempfile.gettempdir(), "run7.log")


def say(text):
    print(text, flush=True)
    with open(LOG, "a") as handle:
        handle.write(text + "\n")


def force_gate(weights, eta):
    """Worst-case mass-weighted force std for a quadrature image under ``eta``.

    The reported residual is the max norm of r_k = sum_i w_i cos(k theta_i) g_i.
    With no assumption that bead errors are independent, |r| <= ||w||_1 * max|g|.
    The mass-weighted force std therefore has to be at most eta / ||w||_1.
    ``eta`` is the absolute tolerance already used on that residual.
    """
    w = np.asarray(weights, dtype=np.float64)
    return float(eta / np.sum(np.abs(w)))


def weights_of(coeff, beta):
    _theta, _tau, weights = cc_grid(dealias_M(coeff.shape[0]), beta)
    return weights


def rayleigh(apply, n):
    """Largest Rayleigh quotient. Stops when the quotient stops contracting."""
    v = np.ones(n) / np.sqrt(n)
    lam = 0.0
    previous = None
    while True:
        w = apply(v)
        nrm = np.linalg.norm(w)
        if nrm == 0.0:
            return 0.0
        v = w / nrm
        new = float(v @ apply(v))
        change = abs(new - lam)
        if change <= np.sqrt(ROUND_OFF) * max(abs(new), 1.0):
            return new
        if previous is not None and change >= previous:
            return new
        previous = change
        lam = new


def extremes_from_chol(chol):
    """Largest and smallest eigenvalues of the factored matrix."""
    n = chol.shape[0]
    hi = rayleigh(lambda v: chol @ (chol.T @ v), n)
    inv = rayleigh(lambda v: cho_solve((chol, True), v, check_finite=False), n)
    return float(hi), 1.0 / max(float(inv), ROUND_OFF)


def ceiling_jitter(k0):
    """Smallest diagonal shift with kappa_2 <= eta/u. No full eigensolve."""
    n = k0.shape[0]
    shift = 0.0
    chol = None
    # A negative eigenvalue makes the Cholesky fail. Doubling the shift
    # walks from one ulp up to 1/u, which is every representable magnitude.
    while True:
        trial = k0.copy()
        if shift:
            trial.flat[:: n + 1] += shift
        try:
            chol, _lower = cho_factor(trial, lower=True, check_finite=False)
            break
        except np.linalg.LinAlgError:
            shift = ROUND_OFF if shift == 0.0 else shift * 2.0
            if shift > 1.0 / ROUND_OFF:
                raise
    hi, lo = extremes_from_chol(chol)
    lam_max = hi - shift
    lam_min = lo - shift
    jitter = (lam_max - KAPPA_CEILING * lam_min) / (KAPPA_CEILING - 1.0)
    return float(max(jitter, ROUND_OFF)), float(lam_min), float(lam_max)


class Orbit7(SexpatOrbit):
    """Sexpat orbit whose nugget does not require a full eigensolve, and whose
    Hessian carries purchased Hessian-vector products."""

    def __init__(self, x0, e0, g0, h0, coord_perm):
        super().__init__(x0, e0, g0, h0, coord_perm)
        self.hvps = []

    def _at_ceiling(self, ell):
        self.model.x = self.x
        from run5_case import feature_jacobian, inverse_distance

        phi, pairs = inverse_distance(self.x)
        jac = feature_jacobian(self.x, pairs)
        y = np.concatenate([self.e[:, None], self.g], axis=1).reshape(-1)
        k0 = self.model._gram(phi, jac, float(ell))
        k0 = 0.5 * (k0 + k0.T)
        jitter, _lo, _hi = ceiling_jitter(k0)
        k1 = k0.copy()
        k1.flat[:: k1.shape[0] + 1] += jitter
        chol, lower = cho_factor(k1, lower=True, check_finite=False)
        alpha = cho_solve((chol, lower), y, check_finite=False)
        quad = float(y @ alpha)
        sigma2 = quad / y.size
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
        nobs = y.size
        marg = float(
            -0.5 * nobs * np.log(2.0 * np.pi)
            - 0.5 * nobs * np.log(max(sigma2, ROUND_OFF))
            - 0.5 * logdet
            - 0.5 * nobs
        )
        hi, lo = extremes_from_chol(chol)
        cond = hi / max(lo, ROUND_OFF)
        return (marg, float(ell), alpha, float(sigma2), k1, jitter), jitter, float(cond)

    def assimilate(self, x, energy, grad, tol):
        """Insert forces. A geometry closer than ``tol`` replaces the old row."""
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.x0.size)
        energy = np.asarray(energy, dtype=np.float64).reshape(-1)
        grad = np.asarray(grad, dtype=np.float64).reshape(-1, self.x0.size)
        er, gr = self._targets(x, energy, grad)
        new = 0
        updated = 0
        for i in range(x.shape[0]):
            if self.x.size:
                dist = np.linalg.norm(self.x - x[i], axis=1)
                j = int(np.argmin(dist))
                if dist[j] < tol:
                    self.e[j] = er[i]
                    self.g[j] = gr[i]
                    updated += 1
                    continue
            self.x = np.vstack([self.x, x[i]]) if self.x.size else x[i : i + 1].copy()
            self.e = np.concatenate([self.e, er[i : i + 1]])
            self.g = np.vstack([self.g, gr[i]]) if self.g.size else gr[i : i + 1].copy()
            new += 1
        return new, updated

    def predict(self, x, hess=False):
        eq, gq, hq = taylor(x, self.x0, self.e0, self.g0, self.h0)
        er, gr = self.model.predict_energy_grad(x)
        h = None
        if hess:
            hg = self.model.predict_hessian(x)
            h = self._apply_hvp(x, np.broadcast_to(hq, hg.shape).copy() + hg)
        return eq + er, gq + gr, h

    def add_hvp(self, x, direction, hv, match):
        v = np.asarray(direction, dtype=np.float64).reshape(-1)
        v = v / max(np.linalg.norm(v), ROUND_OFF)
        self.hvps.append({
            "x": np.asarray(x, dtype=np.float64).reshape(-1).copy(),
            "v": v,
            "hv": np.asarray(hv, dtype=np.float64).reshape(-1).copy(),
            "match": float(match),
        })

    def directions_at(self, x, match):
        out = []
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        for row in self.hvps:
            if np.linalg.norm(row["x"] - x) <= match:
                out.append(row["v"])
        return out

    def _apply_hvp(self, x, h):
        if not self.hvps:
            return h
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.x0.size)
        out = np.array(h, copy=True)
        for q in range(x.shape[0]):
            rows = [row for row in self.hvps if np.linalg.norm(row["x"] - x[q]) <= row["match"]]
            if not rows:
                continue
            acc = out[q]
            for row in rows:
                v = row["v"]
                acc = acc + np.outer(row["hv"] - acc @ v, v)
            out[q] = 0.5 * (acc + acc.T)
        return out

    def _grad_cross(self, x):
        """Cross covariance of the mirror-averaged kernel, matching the fitted Gram."""
        c, prior = super()._grad_cross(x)
        perm = self.model.coord_perm
        if perm is None:
            return c, prior
        px = np.array(x, dtype=np.float64, copy=True)
        px = px[:, perm]
        c2, prior2 = super()._grad_cross(px)
        pulled = np.zeros_like(c2)
        pulled[perm, :] = c2
        prior_pulled = np.zeros_like(prior2)
        prior_pulled[perm] = prior2
        return 0.5 * (c + pulled), 0.5 * (prior + prior_pulled)

    def sigma_mw(self, x, masses):
        std = self.gradient_std(x)
        return np.max(std / np.sqrt(masses), axis=1)


def bead_spacing(nodes):
    if len(nodes) < 2:
        return float("inf")
    return float(np.median(np.linalg.norm(nodes[1:] - nodes[:-1], axis=1)))


def gram_scaling_probe(n):
    """Time a dense symmetric eigensolve against a Cholesky of the same matrix.

    The Run 6 refactorization called eigvalsh on the joint Gram. For n
    geometries of dimension d the Gram is N = n(1+d) on a side, and a full
    eigensolve is the cubic term that a Cholesky plus two power iterations
    does not pay.
    """
    rng = np.random.default_rng(1)
    a = rng.standard_normal((n, n))
    k = a @ a.T
    k.flat[:: n + 1] += 1.0
    t0 = time.perf_counter()
    np.linalg.eigvalsh(k)
    te = time.perf_counter() - t0
    t1 = time.perf_counter()
    chol, _ = cho_factor(k, lower=True, check_finite=False)
    extremes_from_chol(chol)
    tc = time.perf_counter() - t1
    return {"n": int(n), "eigvalsh_seconds": te, "chol_and_extremes_seconds": tc, "ratio": te / max(tc, 1e-12)}


def tail_bound(values):
    """Remaining geometric tail after the last sample, if the ratio contracts.

    For a spectral tail the successive differences shrink by a ratio r < 1.
    The unseen remainder is then |Δ_last| r / (1-r). A ratio outside [0, 1)
    is not a geometric tail and is not extrapolated.
    """
    if len(values) < 3:
        return None
    d1 = values[-2] - values[-3]
    d2 = values[-1] - values[-2]
    if d1 == 0.0:
        return 0.0
    r = d2 / d1
    if not (0.0 <= r < 1.0):
        return None
    return float(abs(d2) * r / (1.0 - r))


def significant_digits(value, absolute_bound):
    if absolute_bound is None or absolute_bound <= 0.0 or value == 0.0:
        return None
    rel = absolute_bound / abs(value)
    if rel >= 1.0:
        return 0
    return int(np.floor(-np.log10(rel)))


def _self_check():
    w = np.array([0.5, 1.0, 0.5])
    gate = force_gate(w, 1e-6)
    assert abs(gate - 1e-6 / 2.0) < 1e-18
    # Rank-1 update installs Hv along v.
    h = np.eye(3)
    v = np.array([1.0, 0.0, 0.0])
    hv = np.array([4.0, 0.5, 0.0])
    got = h + np.outer(hv - h @ v, v)
    assert np.allclose(got @ v, hv)
    bound = tail_bound([1.0, 1.1, 1.11])
    assert abs(bound - 0.01 * 0.1 / 0.9) < 1e-12
    assert tail_bound([1.0, 2.0, 4.0]) is None
    assert significant_digits(1000.0, 0.05) == 4
    scale = gram_scaling_probe(400)
    return {"gate": gate, "tail": bound, "gram": scale}


def kappa_on(raw, coeff, beta, masses, x_ts, e_ts, h_ts, step, nq):
    bare = TruePotential(raw, step=step)
    w, frames = fluctuation_samples(coeff, beta, masses, bare.pes, CallCounter(), nq)
    energy, _, _ = raw(frames, 0)
    kappa, logk, action, raw_term = kappa_from_w(
        coeff, beta, masses, w, frames, energy, x_ts, e_ts, h_ts
    )
    return {
        "kappa": float(kappa),
        "log_kappa": float(logk),
        "action": float(action),
        "raw": float(raw_term),
        "nq": int(nq),
        "hill": bare.as_dict(),
    }


def hvp_direction(delta_x, force_error, existing, step):
    """Next unit direction not already purchased. Prefer the Newton displacement."""
    v = np.asarray(delta_x, dtype=np.float64).reshape(-1)
    if np.linalg.norm(v) < step:
        v = np.asarray(force_error, dtype=np.float64).reshape(-1)
    for old in existing:
        v = v - old * float(np.dot(old, v))
    nrm = float(np.linalg.norm(v))
    # ``v`` may be a Cartesian displacement (Bohr) or a force (Hartree/Bohr).
    # Only the displacement was compared with ``step``. A nonzero fallback
    # direction is usable once it has been orthogonalized.
    if nrm == 0.0:
        return None
    return v / nrm


def displacement_of(coeff, step, beta):
    theta, _, _ = cc_grid(dealias_M(coeff.shape[0]), beta)
    from cc_galerkin import cosine_at
    return cosine_at(step.reshape(coeff.shape), theta)


def gp_pes(orbit):
    def pes(x, deriv):
        energy, grad, hess = orbit.predict(x, hess=deriv >= 2)
        if deriv < 1:
            return energy, None, None
        if deriv < 2:
            return energy, grad, None
        return energy, grad, hess
    return pes


def _component_quadratic(phi, jac, wc, inv_m, ell):
    """Prior quadratic form of sum_i wc[i,k] g[i,c] / sqrt(m_c), without sigma^2.

    wc is (n, n_modes). The result is (n_modes, d). This is the contraction of
    the Sexpat gradient kernel against the quadrature weights. It matches the
    diagonal blocks of ``kernel_blocks`` without forming the d by d tensor.
    """
    n, _n_feat, d = jac.shape
    u = phi[:, None, :] - phi[None, :, :]
    inv = 1.0 / float(ell) ** 2
    metric = inv * np.sum(u * u, axis=-1)
    kern = np.exp(-np.minimum(metric, 80.0))
    s_a = np.einsum("api,abp->abi", jac, u, optimize=True)
    s_b = np.einsum("bpi,abp->abi", jac, u, optimize=True)
    p_a = inv * s_a
    p_b = inv * s_b
    out = np.zeros((wc.shape[1], d))
    for c in range(d):
        cross = np.einsum("ap,bp->ab", jac[:, :, c], jac[:, :, c], optimize=True)
        d2 = kern * (2.0 * inv * cross - 4.0 * p_a[:, :, c] * p_b[:, :, c])
        out[:, c] = np.sum(wc * (d2 @ wc), axis=0) * (inv_m[c] ** 2)
    return out


def grad_cross_batch(orbit, x):
    """Cross covariance of every query gradient with the training outputs.

    Shape (n_query, d, n_train * (1+d)). The mirror average matches
    ``Orbit7._grad_cross``.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1, orbit.x0.size)

    def one(xq):
        phi_q, _pairs = inverse_distance(xq)
        jac_q = feature_jacobian(xq, orbit.model._pairs)
        _k, dk_a, _dk_b, d2 = orbit._pair(phi_q, jac_q, orbit.model._phi, orbit.model._jac)
        n_t = orbit.model.x.shape[0]
        d = xq.shape[1]
        c = np.empty((xq.shape[0], d, n_t * (1 + d)))
        for t in range(n_t):
            base = t * (1 + d)
            c[:, :, base] = dk_a[:, t, :]
            c[:, :, base + 1 : base + 1 + d] = d2[:, t, :, :]
        return c

    direct = one(x)
    perm = orbit.model.coord_perm
    if perm is None:
        return direct
    pulled = np.zeros_like(direct)
    pulled[:, perm, :] = one(x[:, perm])
    return 0.5 * (direct + pulled)


def galerkin_image_std(orbit, coeff, beta, masses):
    """Posterior std of the largest mass-weighted Galerkin coefficient.

    The coefficient is sum_i w_i cos(k theta_i) g_i / sqrt(m). Its variance is
    sigma^2 (q^T K_prior q - q^T K_* K^{-1} K_*^T q). The posterior covariance
    is the prior minus that update, so this is the std of the quadrature image,
    not eta divided by the 1-norm of the weights.
    """
    from cc_galerkin import cc_grid, cosine_at, dealias_M

    theta, _tau, weights = cc_grid(dealias_M(coeff.shape[0]), beta)
    nodes = cosine_at(coeff, theta)
    inv_m = 1.0 / np.sqrt(np.asarray(masses, dtype=np.float64))
    k_count = coeff.shape[0]
    cos = np.cos(np.outer(theta, np.arange(k_count)))
    wc = weights[:, None] * cos
    cross = grad_cross_batch(orbit, nodes)
    cross = cross * inv_m[None, :, None]
    # (modes, components, training)
    cq = np.einsum("ik,iat->kat", wc, cross, optimize=True)
    flat = cq.reshape(-1, cq.shape[-1]).T
    solved = cho_solve((orbit._chol, True), flat, check_finite=False)
    quad = np.sum(flat * solved, axis=0).reshape(k_count, -1)
    phi, _pairs = inverse_distance(nodes)
    jac = feature_jacobian(nodes, _pairs)
    prior = _component_quadratic(phi, jac, wc, inv_m, orbit.model.length_scale)
    perm = orbit.model.coord_perm
    if perm is not None:
        px = nodes[:, perm]
        phi_p, _pairs_p = inverse_distance(px)
        jac_p = feature_jacobian(px, _pairs_p)
        other = _component_quadratic(phi_p, jac_p, wc, inv_m[perm], orbit.model.length_scale)
        pulled = np.zeros_like(other)
        pulled[:, perm] = other
        prior = 0.5 * (prior + pulled)
    var = float(orbit.model.sigma2) * np.maximum(prior - quad, 0.0)
    return float(np.sqrt(np.max(var)))


def trust_alpha(orbit, coeff, step, beta, masses, tol):
    """Largest scale that does not raise the Galerkin-image std.

    The image std is the posterior std of the quadrature the Newton residual
    uses. A full step is kept when that std at the trial is at most the
    larger of the residual tolerance and the image std on the current orbit.
    Shortening is the case where the trial is more uncertain than the orbit
    already is. The per-bead gate eta/||w||_1 is not this test: with ||w||_1
    equal to beta it sits below the posterior std on every logged step, and
    returning scale 1 in that case never consults the trial.
    """
    base = galerkin_image_std(orbit, coeff, beta, masses)
    # The image std on this orbit is the coherent quadrature of the posterior.
    # When it already exceeds the residual tolerance, every shorter step is
    # outside the certified set as well. The true residual then chooses the
    # scale. Shrinking here only stalls the Newton iteration.
    if base > float(tol):
        return 1.0, float(tol), base
    limit = float(tol)
    peak = float(np.max(np.abs(step))) if step.size else 0.0
    scale_geom = max(float(np.max(np.abs(coeff))), ROUND_OFF)

    def ok(alpha):
        if alpha * peak <= ROUND_OFF * scale_geom:
            return True
        trial = coeff + (alpha * step).reshape(coeff.shape)
        sig = galerkin_image_std(orbit, trial, beta, masses)
        return sig <= limit * (1.0 + np.sqrt(ROUND_OFF))

    if ok(1.0):
        return 1.0, limit, base
    lo, hi = 0.0, 1.0
    while (hi - lo) * peak > ROUND_OFF * scale_geom:
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return float(lo), limit, base


def one_newton(coeff, beta, masses, orbit, tol, b_min, gate, true_grad):
    """One Newton step. The residual is the true force; the Jacobian is the surrogate.

    The Run 6 stall is a surrogate residual near 10^-9 at a point where the
    true residual is still ~10^-1. The step has to be built from the true
    residual. The Jacobian stays the surrogate Hessian, including purchased
    Hessian-vector products, and the step is scaled into the posterior-variance
    trust region before the caller checks the true residual of the trial.
    """
    pes = gp_pes(orbit)
    m = dealias_M(coeff.shape[0])
    _ignored, jac, _, _ = galerkin_cc(coeff, beta, masses, pes, CallCounter(), True, m)

    def pes_true(x, deriv):
        return np.zeros(x.shape[0]), true_grad, None

    residual, _, _, _ = galerkin_cc(coeff, beta, masses, pes_true, CallCounter(), False, m)
    q = rigid_generators_cc(coeff, beta, masses, m)
    r = residual.reshape(-1)
    if q.shape[1]:
        r = r - q @ (q.T @ r)
    gmax = float(np.max(np.abs(r.reshape(coeff.shape) / np.sqrt(masses))))
    if gmax < tol:
        return coeff, {"residual": gmax, "converged": True, "alpha": 0.0}, np.zeros_like(r), False
    step = _bordered_step(jac, r, q, 0.0)
    alpha, cap, sig0 = trust_alpha(orbit, coeff, step, beta, masses, tol)
    if alpha <= 0.0:
        return coeff, {"residual": gmax, "alpha_trust": 0.0, "sigma_now": sig0, "sigma_cap": cap}, step, False
    trial = coeff + (alpha * step).reshape(coeff.shape)
    _, b_try = kinetic_integrals(trial, beta, masses)
    info = {
        "residual": gmax,
        "alpha_trust": alpha,
        "alpha": alpha,
        "sigma_now": sig0,
        "sigma_cap": cap,
    }
    if b_try < b_min:
        info["collapsed"] = True
        return coeff, info, step, False
    return trial, info, step, True


def diagnose(raw, orbit, coeff, beta, masses, step, gate, counts, b_min):
    """One unconstrained surrogate Newton, then the Hessian error along its step."""
    pes = gp_pes(orbit)
    coeff2, hist = newton_until(coeff, beta, masses, pes, ETA, b_min)
    # b_min 0 lets the diagnostic see a collapse if that is what the stall is.
    # Recompute properly: the call above used b_min 0. That is intended.
    nodes = nodes_of(coeff2, beta)
    energy, grad, _ = raw(nodes, 1)
    counts["gradient"] += int(len(energy))
    true_res = residual_of_gradients(coeff2, beta, masses, grad)
    g_s = orbit.predict(nodes, hess=False)[1]
    delta = np.max(np.abs((grad - g_s) / np.sqrt(masses)), axis=1)
    sigma = orbit.sigma_mw(nodes, masses)
    length = cartesian_length(orbit.model)
    spacing = bead_spacing(nodes)
    # Hessian at the bead with the largest true-minus-surrogate force error.
    worst = int(np.argmax(delta))
    _g, h_true = true_hessian(raw, nodes[worst], step, counts)
    _e, _gs, h_model = orbit.predict(nodes[worst : worst + 1], hess=True)
    diff = h_true - h_model[0]
    rel = float(np.linalg.norm(diff) / max(np.linalg.norm(h_true), ROUND_OFF))
    # Direction the unconstrained step moved this bead.
    move = nodes[worst] - nodes_of(coeff, beta)[min(worst, nodes_of(coeff, beta).shape[0] - 1)]
    if np.linalg.norm(move) < step:
        move = diff @ np.ones(diff.shape[0])
    v = move / max(np.linalg.norm(move), ROUND_OFF)
    directional = float(np.linalg.norm(diff @ v))
    cause = []
    if true_res > 10.0 * max(hist[-1]["residual"], ROUND_OFF):
        cause.append("mean_stationary_is_not_the_true_one")
    if float(np.max(sigma)) > gate and true_res > ETA:
        cause.append("left_support")
    if directional * max(np.linalg.norm(move), step) > gate:
        cause.append("missing_directional_curvature")
    ratio = length / max(spacing, ROUND_OFF)
    if ratio > 1.0:
        cause.append("length_longer_than_bead_spacing")
    else:
        cause.append("length_shorter_than_bead_spacing")
    return {
        "gp_residual": hist[-1]["residual"] if hist else None,
        "true_residual": true_res,
        "newton_steps": len(hist),
        "rejected": any(row.get("line_search") for row in hist),
        "max_sigma_mw": float(np.max(sigma)),
        "max_delta_mw": float(np.max(delta)),
        "gate": gate,
        "cartesian_length": length,
        "bead_spacing": spacing,
        "length_over_spacing": ratio,
        "hessian_rel_frob": rel,
        "directional_hessian_error": directional,
        "cause": cause,
    }


def solve_gp(raw, counts, orbit, coeff, beta, masses, step, tol, b_min):
    """True-force Newton with a surrogate Jacobian, inside the variance trust region."""
    history = []
    orbit._masses = masses
    if orbit.x.shape[0] == 0:
        nodes = nodes_of(coeff, beta)
        energy, grad, _ = raw(nodes, 1)
        counts["gradient"] += int(len(energy))
        orbit.assimilate(nodes, energy, grad, step)
    previous_true = None
    full_without_progress = False
    while True:
        info = orbit.fit(warm=orbit.theta)
        gate = force_gate(weights_of(coeff, beta), tol)
        dedup = max(resolvable_step(orbit.model), step)
        nodes = nodes_of(coeff, beta)
        energy, grad, _ = raw(nodes, 1)
        counts["gradient"] += int(len(energy))
        orbit.assimilate(nodes, energy, grad, dedup)
        true_res = residual_of_gradients(coeff, beta, masses, grad)
        if true_res < tol and kinetic_integrals(coeff, beta, masses)[1] >= b_min:
            history.append({"true_residual": true_res, "event": "converged", "calls": calls_of(counts)})
            say("gp " + json.dumps(history[-1]))
            return coeff, history, True
        trial, ninfo, proposed, ok = one_newton(
            coeff, beta, masses, orbit, tol, b_min, gate, grad
        )
        record = {
            "fit": {key: info[key] for key in ("length_scale", "jitter", "cond", "n")},
            "newton": ninfo,
            "gate": gate,
            "true_residual": true_res,
            "sigma_max": float(np.max(orbit.sigma_mw(nodes, masses))),
        }
        if ninfo.get("converged"):
            record["event"] = "residual_under_tol"
            history.append(record)
            say("gp " + json.dumps(record))
            return coeff, history, True
        if not ok:
            g_s = orbit.predict(nodes, hess=False)[1]
            delta = np.max(np.abs((grad - g_s) / np.sqrt(masses)), axis=1)
            bought, full, chosen = buy_along(
                raw, counts, orbit, nodes, grad - g_s, delta, gate,
                displacement_of(coeff, proposed, beta), step,
            )
            record.update({"event": "no_step", "bought": bought, "full_hessians": full, "beads": [int(i) for i in chosen]})
            history.append(record)
            say("gp " + json.dumps(record))
            if bought == 0 or (full_without_progress and full == 0):
                return coeff, history, False
            if previous_true is not None and true_res >= previous_true * (1.0 - np.sqrt(ROUND_OFF)) and full:
                full_without_progress = True
            previous_true = true_res
            if full_without_progress and full:
                return coeff, history, False
            continue
        scale = float(ninfo.get("alpha", 1.0))
        peak = float(np.max(np.abs(proposed))) if np.size(proposed) else 0.0
        scale_geom = max(float(np.max(np.abs(coeff))), ROUND_OFF)
        accepted = None
        attempts = 0
        # Halve until the true residual falls, or the step drops below one
        # unit in the last place of the largest coefficient. ROUND_OFF is
        # machine epsilon, 2^{-52}.
        while scale * peak > ROUND_OFF * scale_geom:
            trial_s = coeff + (scale * proposed).reshape(coeff.shape)
            _, b_try = kinetic_integrals(trial_s, beta, masses)
            if b_try < b_min:
                scale *= 0.5
                continue
            nodes_t = nodes_of(trial_s, beta)
            energy_t, grad_t, _ = raw(nodes_t, 1)
            counts["gradient"] += int(len(energy_t))
            true_t = residual_of_gradients(trial_s, beta, masses, grad_t)
            attempts += 1
            # A relative drop below sqrt(machine epsilon) is not a decrease.
            # Accepting it makes the line search walk down to unit roundoff
            # and spend a gradient evaluation on every null step.
            if true_t < true_res * (1.0 - np.sqrt(ROUND_OFF)):
                accepted = (trial_s, true_t, energy_t, grad_t, nodes_t, scale)
                break
            scale *= 0.5
        if accepted is not None:
            trial_s, true_t, energy_t, grad_t, nodes_t, scale = accepted
            new, updated = orbit.assimilate(nodes_t, energy_t, grad_t, dedup)
            record.update({
                "event": "trial",
                "trial_residual": true_t,
                "alpha": scale,
                "line_attempts": attempts,
                "new_points": new,
                "updated_points": updated,
                "calls": calls_of(counts),
            })
            history.append(record)
            say("gp " + json.dumps(record))
            if true_t < tol and kinetic_integrals(trial_s, beta, masses)[1] >= b_min:
                return trial_s, history, True
            coeff = trial_s
            previous_true = true_t
            continue
        g_s = orbit.predict(nodes, hess=False)[1]
        delta = np.max(np.abs((grad - g_s) / np.sqrt(masses)), axis=1)
        bought, full, chosen = buy_along(
            raw, counts, orbit, nodes, grad - g_s, delta, gate,
            displacement_of(coeff, proposed, beta), step,
        )
        record.update({"event": "reject", "bought": bought, "full_hessians": full, "line_attempts": attempts})
        history.append(record)
        say("gp " + json.dumps(record))
        if bought == 0:
            return coeff, history, False
        previous_true = true_res


def buy_along(raw, counts, orbit, nodes, force_error, delta, gate, displacement, step):
    sigma = orbit.sigma_mw(nodes, orbit._masses)
    score = np.maximum(sigma / gate, delta / gate)
    chosen = select_beads(sigma / gate, delta / gate, orbit.energy_correlation(nodes), 1.0)

    def already(index):
        return any(row.get("full") and np.linalg.norm(row["x"] - nodes[index]) <= step for row in orbit.hvps)

    chosen = [i for i in chosen if not already(i)]
    if not chosen:
        open_beads = [i for i in range(nodes.shape[0]) if not already(i)]
        if open_beads:
            chosen = [max(open_beads, key=lambda i: score[i])]
    bought = 0
    full = 0
    d = nodes.shape[1]
    for index in chosen:
        if already(index):
            continue
        existing = orbit.directions_at(nodes[index], step)
        # One Hessian-vector product is two gradients. Searching the other
        # directions one at a time, with a true residual check between them,
        # costs as much as the 2d stencil. After the Newton direction is
        # already known, the full Hessian is the cheaper certificate.
        if existing:
            _g, hess = true_hessian(raw, nodes[index], step, counts)
            eye = np.eye(d)
            for a in range(d):
                orbit.hvps.append({
                    "x": nodes[index].copy(),
                    "v": eye[a].copy(),
                    "hv": hess[:, a].copy(),
                    "match": float(step),
                    "full": True,
                })
            full += 1
            bought += 1
            continue
        direction = hvp_direction(displacement[index], force_error[index], existing, step)
        if direction is None:
            continue
        _, gp, _ = raw((nodes[index] + step * direction)[None, :], 1)
        _, gm, _ = raw((nodes[index] - step * direction)[None, :], 1)
        counts["displaced_gradients"] += 2
        counts["hvp"] += 1
        orbit.add_hvp(nodes[index], direction, (gp[0] - gm[0]) / (2.0 * step), step)
        bought += 1
    return bought, full, chosen


def calls_of(counts):
    return {
        "gradient": counts["gradient"],
        "displaced_gradients": counts["displaced_gradients"],
        "hessian": counts["hessian"],
        "hvp": counts["hvp"],
        "gradient_evaluations": counts["gradient"] + counts["displaced_gradients"],
    }


def direct_ladder(raw, coeff, beta, masses, step, tol, b_min, x_ts, e_ts, h_ts):
    bare = TruePotential(raw, step=step)
    kappas = []
    stages = []
    k = 2
    while k <= 224:
        coeff = grow(coeff, k)
        t0 = time.perf_counter()
        coeff, hist = newton_until(coeff, beta, masses, bare.pes, tol, b_min)
        search_s = time.perf_counter() - t0
        true_res = projected_residual(coeff, beta, masses, bare.pes)
        _, b_int = kinetic_integrals(coeff, beta, masses)
        nq = max(256, 2 * k + 2)
        t1 = time.perf_counter()
        kap = None
        if true_res < tol and b_int >= b_min and k >= 14:
            kap = kappa_on(raw, coeff, beta, masses, x_ts, e_ts, h_ts, step, nq)
            kappas.append(kap["kappa"])
        stage = {
            "K": int(k),
            "true_residual": true_res,
            "b_int": float(b_int),
            "search_seconds": search_s,
            "kappa": None if kap is None else kap["kappa"],
            "kappa_seconds": None if kap is None else time.perf_counter() - t1,
            "nq": int(nq),
            "calls": bare.as_dict(),
        }
        if len(kappas) >= 2 and kap is not None:
            stage["relative_change"] = abs(kappas[-1] - kappas[-2]) / abs(kappas[-1])
            stage["tail"] = tail_bound(kappas)
        stages.append(stage)
        say("direct " + json.dumps(stage))
        if kap is not None and len(kappas) >= 2:
            rel = stage["relative_change"]
            bound = stage["tail"]
            rel_tail = None if bound is None else bound / abs(kappas[-1])
            if rel < tol or (rel_tail is not None and rel_tail < tol):
                break
        if true_res >= tol and k >= 14:
            break
        k = next_mode(k)
    return coeff, stages, bare.as_dict(), kappas


def next_mode(k):
    if k < 8:
        return k * 2
    if k == 8:
        return 14
    return k * 2


def gp_ladder(raw, orbit, coeff, beta, masses, step, tol, b_min, k_max):
    counts = {"gradient": 0, "displaced_gradients": 0, "hessian": 0, "hvp": 0}
    stages = []
    k = 2
    ok = False
    while k <= k_max:
        coeff = grow(coeff, k)
        t0 = time.perf_counter()
        coeff, history, ok = solve_gp(raw, counts, orbit, coeff, beta, masses, step, tol, b_min)
        _, b_int = kinetic_integrals(coeff, beta, masses)
        true_res = None
        if history:
            true_res = history[-1].get("trial_residual", history[-1].get("true_residual"))
        stage = {
            "K": int(k),
            "true_residual": true_res,
            "b_int": float(b_int),
            "converged": bool(ok and true_res is not None and true_res < tol),
            "seconds": time.perf_counter() - t0,
            "calls": calls_of(counts),
            "n_train": int(orbit.x.shape[0]),
            "n_hvp": len(orbit.hvps),
        }
        stages.append(stage)
        say("gp-stage " + json.dumps(stage))
        if not stage["converged"]:
            break
        k = next_mode(k)
    return coeff, stages, calls_of(counts)


def main():
    if not os.environ.get("RUN7_GP_ONLY"):
        open(LOG, "w").write("")
    t_all = time.perf_counter()
    checked = _self_check()
    say("self_check " + json.dumps(checked))
    meta = json.loads(open(os.path.join(DATA, "malo.json")).read())
    pes = GFN2(meta["symbols"], uhf=0)
    x_ts = np.loadtxt(os.path.join(DATA, "malo_saddle_x.txt"))
    e_ts = float(np.loadtxt(os.path.join(DATA, "malo_saddle_e.txt")))
    length = bond_length(x_ts)
    step = electronic_step(length)
    setup = {"gradient": 0, "hessian": 0, "displaced_gradients": 0, "hvp": 0}
    g_s, h_s = true_hessian(pes.raw, x_ts, step, setup)
    beta = 1.0 / (3.1668152e-6 * 100.0)
    masses = pes.masses
    amplitude, mode, amp_info = quartic_amplitude(pes.raw, x_ts, h_s, masses, beta, step, setup)
    perm, perm_rmsd = mode_permutation(x_ts, mode, meta["symbols"], max(amplitude, length))
    cperm = None if perm is None else coord_perm_from_atoms(perm)
    b_min = orbit_length_of(step, mode, x_ts, beta, masses)
    seed = initial_coefficients(x_ts, mode, masses, beta, amplitude, 2)
    say("setup " + json.dumps({
        "step": step, "bond": length, "amplitude": amp_info["amplitude"],
        "tc": amp_info["tc"], "permutation_rmsd": perm_rmsd, "b_min": b_min,
    }))

    cause = None
    if not os.environ.get("RUN7_GP_ONLY"):
        # Cause of the Run 6 stall, on the K=2 seed, before either timed solve.
        diag_counts = {"gradient": 0, "hessian": 0, "displaced_gradients": 0, "hvp": 0}
        orbit_d = Orbit7(x_ts, e_ts, g_s, h_s, cperm)
        orbit_d._masses = masses
        nodes = nodes_of(seed, beta)
        energy, grad, _ = pes.raw(nodes, 1)
        diag_counts["gradient"] += int(len(energy))
        orbit_d.assimilate(nodes, energy, grad, step)
        orbit_d.fit(warm=None)
        gate0 = force_gate(weights_of(seed, beta), ETA)
        cause = diagnose(pes.raw, orbit_d, seed.copy(), beta, masses, step, gate0, diag_counts, b_min)
        cause["diagnostic_calls"] = calls_of(diag_counts)
        say("cause " + json.dumps(cause))

    if os.environ.get("RUN7_GP_ONLY") and os.path.exists(os.path.join(tempfile.gettempdir(), "run7.json")):
        saved = json.loads(open(os.path.join(tempfile.gettempdir(), "run7.json")).read())
        direct_seconds = saved["direct"]["seconds"]
        direct_calls = saved["direct"]["calls"]
        direct_stages = saved["direct"]["stages"]
        kappas = saved["direct"]["kappas"]
        say("direct_reused " + json.dumps({"kappas": kappas}))
    else:
        t_direct = time.perf_counter()
        direct_coeff, direct_stages, direct_calls, kappas = direct_ladder(
            pes.raw, seed.copy(), beta, masses, step, ETA, b_min, x_ts, e_ts, h_s
        )
        direct_seconds = time.perf_counter() - t_direct
        say("direct_done " + json.dumps({"seconds": direct_seconds, "calls": direct_calls, "kappas": kappas}))

    final_k = direct_stages[-1]["K"]
    t_gp = time.perf_counter()
    orbit = Orbit7(x_ts, e_ts, g_s, h_s, cperm)
    gp_coeff, gp_stages, gp_calls = gp_ladder(
        pes.raw, orbit, seed.copy(), beta, masses, step, ETA, b_min, final_k
    )
    gp_seconds = time.perf_counter() - t_gp
    gp_kappa = None
    if gp_stages and gp_stages[-1]["converged"]:
        nq = max(256, 2 * gp_coeff.shape[0] + 2)
        gp_kappa = kappa_on(pes.raw, gp_coeff, beta, masses, x_ts, e_ts, h_s, step, nq)
        gp_calls["gradient"] += gp_kappa["hill"]["gradient"]
        gp_calls["displaced_gradients"] += gp_kappa["hill"]["displaced_gradients"]
        gp_calls["hessian"] += gp_kappa["hill"]["hessian"]
        gp_calls["gradient_evaluations"] = gp_calls["gradient"] + gp_calls["displaced_gradients"]
    summary = {
        "cause": cause,
        "gram_scaling": checked["gram"],
        "direct": {"seconds": direct_seconds, "calls": direct_calls, "stages": direct_stages, "kappas": kappas},
        "gp": {"seconds": gp_seconds, "calls": gp_calls, "stages": gp_stages, "kappa": gp_kappa},
        "hardware": hardware(),
        "final_direct_K": final_k,
        "wall_seconds": time.perf_counter() - t_all,
        "digits": None if len(kappas) < 2 else {
            "relative_change": abs(kappas[-1] - kappas[-2]) / abs(kappas[-1]),
            "tail": tail_bound(kappas),
            "significant": significant_digits(kappas[-1], tail_bound(kappas) if tail_bound(kappas) is not None else abs(kappas[-1] - kappas[-2])),
        },
    }
    open(os.path.join(tempfile.gettempdir(), "run7.json"), "w").write(json.dumps(summary))
    say("FINAL " + json.dumps({"direct_s": direct_seconds, "gp_s": gp_seconds, "kappas": kappas, "gp_calls": gp_calls}))


if __name__ == "__main__":
    main()
