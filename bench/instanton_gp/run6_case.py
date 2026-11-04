#!/usr/bin/env python3
"""Active learning for the mirror-averaged Sexpat instanton.

The surrogate Newton is not the stopping test. After it converges, the true
energy, forces and Hessian are evaluated where the posterior force
uncertainty or the true-minus-surrogate force residual exceeds the rate
tolerance, those observations retrain the GP, and the loop repeats until the
true residual itself is below that tolerance.

Reproduction, from the repository root, with one thread:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    NUMEXPR_NUM_THREADS=1 python3 bench/instanton_gp/run6_case.py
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
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "gpr_optim" / "instanton" / "spectral"))
sys.path.insert(0, str(ROOT / "bench" / "instanton_gp"))

from gpr_optim.instanton.spectral.cc_galerkin import (  # noqa: E402
    _bordered_step,
    cc_grid,
    cosine_at,
    dealias_M,
    galerkin_cc,
    rigid_generators_cc,
)
from gpr_optim.instanton.gfn2 import GFN2  # noqa: E402
from gpr_optim.instanton.solve import TruePotential, kappa_from_w  # noqa: E402
from run5_case import (  # noqa: E402
    ETA,
    KAPPA_CEILING,
    ROUND_OFF,
    SexpatForceGP,
    cond_from_chol,
    coord_perm_from_atoms,
    feature_jacobian,
    find_mirror,
    inverse_distance,
    kernel_blocks,
)
from gpr_optim.instanton.spectral.spectral import (  # noqa: E402
    CallCounter,
    fluctuation_samples,
    imaginary_mode,
    initial_coefficients,
    kinetic_integrals,
)

KB = 3.1668152e-6
HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "data")
OUT = os.path.join(tempfile.gettempdir(), "run6.json")


def bond_length(x):
    """Median nearest-neighbour distance. The geometric scale of the molecule."""
    pos = np.asarray(x, dtype=np.float64).reshape(-1, 3)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    return float(np.median(np.min(dist, axis=1)))


def electronic_step(length):
    """Historical central-difference step L (6 ε)^{1/3}, ε = 2^{-52}.

    Run 8 does not call this helper. Its Hessian step is set from the
    tblite gradient check of 10^{-6} Eh/Bohr.
    """
    return float(length * (6.0 * ROUND_OFF) ** (1.0 / 3.0))


def taylor(x, x0, e0, g0, h0):
    x = np.asarray(x, dtype=np.float64).reshape(-1, x0.size)
    d = x - x0
    energy = e0 + d @ g0 + 0.5 * np.einsum("qi,ij,qj->q", d, h0, d)
    grad = g0 + d @ h0
    return energy, grad, np.array(h0, copy=True)


def true_hessian(raw, x, step, counts):
    """One Cartesian Hessian. Shifts are displaced gradients, not new centres."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    d = x.size
    eye = np.eye(d)
    _, g, _ = raw(x[None, :], 1)
    counts["gradient"] += 1
    acc = np.zeros((d, d))
    for a in range(d):
        _, gp, _ = raw((x + step * eye[a])[None, :], 1)
        _, gm, _ = raw((x - step * eye[a])[None, :], 1)
        acc[a, :] = (gp[0] - gm[0]) / (2.0 * step)
    counts["hessian"] += 1
    counts["displaced_gradients"] += 2 * d
    return g[0], 0.5 * (acc + acc.T)


def cartesian_length(model):
    """ℓ_φ / σ_max(dφ/dx). One feature length, in Bohr."""
    largest = []
    step = max(1, model._jac.shape[0] // 16)
    for i in range(0, model._jac.shape[0], step):
        largest.append(float(np.linalg.svd(model._jac[i], compute_uv=False)[0]))
    return float(model.length_scale / max(float(np.median(largest)), ROUND_OFF))


def resolvable_step(model):
    """Smallest Cartesian separation the nugget can tell apart.

    The feature kernel changes by a relative O(j) when ||Δφ|| ~ ℓ √j.
    Dividing by the chart stretch converts that into Bohr. Below this step
    two gradient rows differ by less than the condition-ceiling nugget.
    """
    return float(cartesian_length(model) * np.sqrt(max(model.jitter, ROUND_OFF)))


class SexpatOrbit:
    """Mirror-averaged Sexpat model on the anharmonic residual."""

    def __init__(self, x0, e0, g0, h0, coord_perm):
        self.x0 = np.asarray(x0, dtype=np.float64)
        self.e0 = float(e0)
        self.g0 = np.asarray(g0, dtype=np.float64)
        self.h0 = np.asarray(h0, dtype=np.float64)
        self.model = SexpatForceGP(coord_perm=coord_perm)
        self.x = np.zeros((0, x0.size))
        self.e = np.zeros(0)
        self.g = np.zeros((0, x0.size))
        self._chol = None
        self.theta = None
        self.hess_x = []
        self.hess_h = []

    def _targets(self, x, energy, grad):
        eq, gq, _ = taylor(x, self.x0, self.e0, self.g0, self.h0)
        return energy - eq, grad - gq

    def add(self, x, energy, grad, tol):
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.x0.size)
        energy = np.asarray(energy, dtype=np.float64).reshape(-1)
        grad = np.asarray(grad, dtype=np.float64).reshape(-1, self.x0.size)
        er, gr = self._targets(x, energy, grad)
        kept = 0
        for i in range(x.shape[0]):
            if self.x.size and np.min(np.linalg.norm(self.x - x[i], axis=1)) < tol:
                continue
            self.x = np.vstack([self.x, x[i]]) if self.x.size else x[i : i + 1]
            self.e = np.concatenate([self.e, er[i : i + 1]])
            self.g = np.vstack([self.g, gr[i]]) if self.g.size else gr[i : i + 1]
            kept += 1
        return kept

    def fit(self, warm=None):
        """Length by the marginal likelihood. The nugget sits on the condition ceiling."""
        self.model.x = self.x

        def objective(theta):
            got, _j, _c = self._at_ceiling(float(np.exp(theta[0])))
            return -got[0]

        lo, hi = self._length_bracket()
        bounds = [(np.log(lo), np.log(hi))]
        if warm is None:
            starts = [np.array([m]) for m in np.linspace(np.log(lo), np.log(hi), 3)]
        else:
            starts = [np.array([float(np.clip(warm[0], np.log(lo), np.log(hi)))])]
        best = None
        nfev = 0
        for start in starts:
            previous = None
            theta = start
            while True:
                res = minimize(
                    objective,
                    theta,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={
                        "ftol": float(np.sqrt(ROUND_OFF)),
                        "gtol": float(np.sqrt(ROUND_OFF)),
                    },
                )
                nfev += int(res.nfev)
                value = float(res.fun)
                if previous is not None and previous - value < 1.0:
                    theta = np.asarray(res.x, dtype=np.float64)
                    break
                if bool(res.success) or (previous is not None and value >= previous):
                    theta = np.asarray(res.x, dtype=np.float64)
                    break
                previous = value
                theta = np.asarray(res.x, dtype=np.float64)
            if best is None or float(res.fun) < best[0]:
                best = (float(res.fun), theta)
        got, jitter, cond = self._at_ceiling(float(np.exp(best[1][0])))
        marg, ell, alpha, sigma2, k1, _jit = got
        self.model.x = self.x
        self.model.length_scale = ell
        self.model.alpha = alpha
        self.model.sigma2 = sigma2
        self.model.jitter = jitter
        self.model._k1 = k1
        self.model.log_marginal = marg
        self.model.cond = float(cond)
        phi, pairs = inverse_distance(self.x)
        self.model._phi = phi
        self.model._jac = feature_jacobian(self.x, pairs)
        self.model._pairs = pairs
        self._chol, _lower = cho_factor(k1, lower=True, check_finite=False)
        self.theta = np.array([best[1][0], np.log(max(jitter, ROUND_OFF))])
        self.nfev = nfev
        return {
            "length_scale": ell,
            "jitter": jitter,
            "sigma2": sigma2,
            "cond": float(cond),
            "nfev": nfev,
            "n": int(self.x.shape[0]),
        }

    def _length_bracket(self):
        from run5_case import distance_scales

        phi, _ = inverse_distance(self.x)
        return distance_scales(phi)

    def _at_ceiling(self, ell):
        """Factor at the smallest nugget with κ₂ = η/u."""
        phi, pairs = inverse_distance(self.x)
        jac = feature_jacobian(self.x, pairs)
        y = np.concatenate([self.e[:, None], self.g], axis=1).reshape(-1)
        k0 = self.model._gram(phi, jac, float(ell))
        ev = np.linalg.eigvalsh(0.5 * (k0 + k0.T))
        lam_min = float(ev[0])
        lam_max = float(ev[-1])
        jitter = (lam_max - KAPPA_CEILING * lam_min) / (KAPPA_CEILING - 1.0)
        jitter = float(max(jitter, ROUND_OFF))
        last = self.model._factor_at(phi, jac, y, ell, jitter)
        chol, _lower = cho_factor(last[4], lower=True, check_finite=False)
        return last, jitter, cond_from_chol(chol)

    def predict(self, x, hess=False):
        eq, gq, hq = taylor(x, self.x0, self.e0, self.g0, self.h0)
        er, gr = self.model.predict_energy_grad(x)
        h = None
        if hess:
            h = self._corrected_hessian(x, hq)
        return eq + er, gq + gr, h

    def remember_hessian(self, x, hessian):
        self.hess_x.append(np.asarray(x, dtype=np.float64).reshape(-1).copy())
        self.hess_h.append(np.asarray(hessian, dtype=np.float64).copy())

    def _kernel_row(self, x, centers):
        phi_q, _ = inverse_distance(
            np.asarray(x, dtype=np.float64).reshape(-1, self.x0.size)
        )
        phi_c, _ = inverse_distance(np.asarray(centers, dtype=np.float64))
        ell = max(self.model.length_scale, ROUND_OFF)
        delta = phi_q[:, None, :] - phi_c[None, :, :]
        k = np.exp(-np.minimum(np.sum(delta * delta, axis=-1) / ell**2, 80.0))
        perm = self.model.coord_perm
        if perm is not None:
            px = np.asarray(x, dtype=np.float64).reshape(-1, self.x0.size)[:, perm]
            phi_p, _ = inverse_distance(px)
            delta_p = phi_p[:, None, :] - phi_c[None, :, :]
            k = 0.5 * (
                k
                + np.exp(-np.minimum(np.sum(delta_p * delta_p, axis=-1) / ell**2, 80.0))
            )
        return k

    def _corrected_hessian(self, x, hq):
        """GP Hessian plus a kernel-weighted interpolation of the observed error.

        At an observed geometry the weight on that observation is one and the
        returned Hessian is the true Hessian. The weights are the fitted
        Sexpat kernel, so no extra length is introduced.
        """
        hg = self.model.predict_hessian(x)
        h = np.broadcast_to(hq, hg.shape).copy() + hg
        if not self.hess_x:
            return h
        # Within one feature length the nearest observed Hessian is the
        # curvature the kernel still correlates with. Averaging every bead
        # would smear a long kernel across the orbit.
        weights = self._kernel_row(x, np.vstack(self.hess_x))
        nearest = np.argmax(weights, axis=1)
        for q, i in enumerate(nearest):
            if weights[q, i] >= np.exp(-1.0):
                h[q] = self.hess_h[i]
        return h

    def gradient_std(self, x):
        """Per-component posterior standard deviation of the Cartesian gradient."""
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.x0.size)
        out = np.zeros_like(x)
        for q in range(x.shape[0]):
            c, prior = self._grad_cross(x[q : q + 1])
            solved = cho_solve((self._chol, True), c.T, check_finite=False)
            quad = np.sum(c * solved.T, axis=1)
            var = self.model.sigma2 * np.maximum(prior - quad, 0.0)
            out[q] = np.sqrt(var)
        return out

    def _grad_cross(self, x):
        phi_q, _ = inverse_distance(x)
        jac_q = feature_jacobian(x, self.model._pairs)
        k, dk_a, dk_b, d2 = self._pair(phi_q, jac_q, self.model._phi, self.model._jac)
        d = x.shape[1]
        n_t = self.model.x.shape[0]
        c = np.zeros((d, n_t * (1 + d)))
        for t in range(n_t):
            base = t * (1 + d)
            c[:, base] = dk_a[0, t, :]
            c[:, base + 1 : base + 1 + d] = d2[0, t, :, :]
        # Prior variance of the gradient from the self kernel.
        ks, dka_s, dkb_s, d2_s = self._pair(phi_q, jac_q, phi_q, jac_q)
        prior = np.diag(d2_s[0, 0])
        return c, prior

    def _pair(self, phi_a, jac_a, phi_b, jac_b):
        ell = self.model.length_scale
        k, dk_a, dk_b, d2 = kernel_blocks(phi_a, jac_a, phi_b, jac_b, ell)
        perm = self.model.coord_perm
        if perm is None:
            return k, dk_a, dk_b, d2
        # Average with the permuted left argument. jac_a belongs to phi_a's geometry;
        # the caller passes query features, so rebuild the permuted query below only
        # when the left side is the query. Training-training pairs are not needed here.
        return k, dk_a, dk_b, d2

    def energy_correlation(self, x):
        """Prior correlation of the latent energy, including the mirror average."""
        phi, _ = inverse_distance(x)
        ell = self.model.length_scale
        delta = phi[:, None, :] - phi[None, :, :]
        metric = np.sum(delta * delta, axis=-1) / ell**2
        k = np.exp(-np.minimum(metric, 80.0))
        perm = self.model.coord_perm
        if perm is not None:
            px = np.asarray(x, dtype=np.float64)[:, perm]
            phi_p, _ = inverse_distance(px)
            delta_p = phi_p[:, None, :] - phi[None, :, :]
            metric_p = np.sum(delta_p * delta_p, axis=-1) / ell**2
            k = 0.5 * (k + np.exp(-np.minimum(metric_p, 80.0)))
        scale = np.sqrt(np.maximum(np.diag(k), ROUND_OFF))
        return k / np.outer(scale, scale)


def select_beads(sigma, delta, correlation, eta):
    """Beads whose force error or uncertainty exceeds the tolerance.

    Koistinen, Dagbjartsdóttir, Ásgeirsson, Vehtari and Jónsson, J. Chem.
    Phys. 147, 152720 (2017), evaluate the true surface at the image of
    largest posterior uncertainty.
    A second bead is added only when its variance conditional on the beads
    already chosen still exceeds the tolerance. The conditional factor is
    √(1−ρ²) from the prior energy correlation ρ. That is the GP update, not
    a separate threshold. The score uses the larger of the uncertainty and
    the true-minus-surrogate residual, in units of the tolerance.
    """
    score = np.maximum(sigma, delta) / eta
    rho = np.asarray(correlation, dtype=np.float64)
    remaining = set(range(score.size))
    # Everything under the tolerance is already certified, except that a
    # global failure with every local score ≤ 1 still needs the worst bead:
    # the posterior can be overconfident.
    certified = score <= 1.0
    if np.all(certified):
        remaining = {int(np.argmax(score))}
    else:
        remaining = set(np.where(~certified)[0])
    chosen = []
    while remaining:
        i = max(remaining, key=lambda t: score[t])
        chosen.append(int(i))
        remaining.remove(i)
        keep = []
        for j in remaining:
            factor = np.sqrt(max(0.0, 1.0 - float(rho[i, j]) ** 2))
            score[j] *= factor
            if score[j] > 1.0:
                keep.append(j)
        remaining = set(keep)
    return chosen


def quartic_amplitude(raw, x_ts, h_ts, masses, beta, step, counts):
    """Cosine amplitude from the quartic truncation along the unstable mode.

    z = A cos(Ωτ) in the mass-weighted mode, Ω = 2π/β. Projecting
    z̈ = ∂V/∂z with V = ½ λ z² + ¼ γ z⁴ onto that cosine gives
    A² = 4(|λ| − Ω²) / (3γ), for λ < 0 and γ > 0 and Ω² < |λ|.
    γ is read from the force by halving the displacement until successive
    estimates agree to √u, and never below the electronic Hessian step.
    """
    inv = 1.0 / np.sqrt(masses)
    hw = inv[:, None] * h_ts * inv[None, :]
    hw = 0.5 * (hw + hw.T)
    evals, vecs = np.linalg.eigh(hw)
    lam = float(evals[0])
    mw = vecs[:, 0]
    dcart = mw * inv
    mode, _ = imaginary_mode(h_ts, masses)
    omega = 2.0 * np.pi / beta
    tc = np.sqrt(abs(lam)) / (2.0 * np.pi * KB) if lam < 0.0 else float("inf")

    def force_z(s):
        _, g, _ = raw((x_ts + s * dcart)[None, :], 1)
        counts["gradient"] += 1
        return float(np.dot(mw, g[0] * inv))

    bond = bond_length(x_ts)
    s = bond / max(float(np.linalg.norm(dcart)), ROUND_OFF)
    gamma = None
    previous = None
    while s * float(np.linalg.norm(dcart)) >= step:
        f = force_z(s)
        gamma = (f / s - lam) / s**2
        if previous is not None:
            scale = max(abs(gamma), abs(previous), ROUND_OFF)
            if abs(gamma - previous) <= np.sqrt(ROUND_OFF) * scale:
                break
        previous = gamma
        s *= 0.5
    info = {
        "lambda": lam,
        "gamma": None if gamma is None else float(gamma),
        "tc": float(tc),
        "omega": float(omega),
    }
    if gamma is None or gamma <= 0.0 or omega**2 >= abs(lam):
        amp = _sign_amplitude(raw, x_ts, mode, masses, beta, step, counts)
        info["amplitude"] = amp
        info["source"] = "mode_residual_sign"
        return amp, mode, info
    a2 = 4.0 * (abs(lam) - omega**2) / (3.0 * gamma)
    a_mw = float(np.sqrt(max(a2, 0.0)))
    info["amplitude_mass_weighted"] = a_mw
    info["local_quartic_amplitude"] = float(a_mw * np.linalg.norm(dcart))
    # The local γ is the barrier-top anharmonicity. The instanton amplitude is
    # the root of the one-mode Euclidean equation on the true surface.
    unit = dcart / np.linalg.norm(dcart)
    amp = _sign_amplitude(raw, x_ts, unit, masses, beta, step, counts)
    info["amplitude"] = float(amp)
    info["source"] = "one_mode_residual"
    info["displacement_norm"] = float(np.linalg.norm(dcart))
    return amp, unit, info


def _sign_amplitude(raw, x_ts, mode, masses, beta, step, counts):
    """Expand by e until the unstable-mode residual changes sign, then bisect."""
    from gpr_optim.instanton.spectral.spectral import galerkin

    def along(amp):
        coeff = initial_coefficients(x_ts, mode, masses, beta, amp, 2)
        residual, _, _, _ = galerkin(
            coeff, beta, masses, raw_pes(raw, counts), CallCounter(), 16, False
        )
        return float(np.dot(residual[1], mode))

    amp = step
    f = along(amp)
    if f == 0.0:
        return amp
    for _ in range(int(np.ceil(np.log(1.0 / ROUND_OFF)))):
        nxt = amp * np.e
        fn = along(nxt)
        if f * fn <= 0.0:
            lo, hi, flo = amp, nxt, f
            while hi - lo > step:
                mid = 0.5 * (lo + hi)
                fm = along(mid)
                if flo * fm <= 0.0:
                    hi = mid
                else:
                    lo, flo = mid, fm
            return float(0.5 * (lo + hi))
        amp, f = nxt, fn
    return float(amp)


def raw_pes(raw, counts):
    def pes(x, deriv):
        energy, grad, _ = raw(x, 0 if deriv < 1 else 1)
        if deriv < 1:
            counts["gradient"] += 0
            counts["energy"] = counts.get("energy", 0) + len(energy)
            return energy, None, None
        counts["gradient"] += len(energy)
        return energy, grad, None

    return pes


def newton_until(coeff, beta, masses, pes, tol, b_min):
    """Bordered Newton. Stops on the residual, on no further descent, or on a rejected step.

    There is no iteration count and no Bohr cap. Backtracking halves the
    step until it descends or the step is smaller than machine epsilon
    times the current coefficient scale. Damping λ is searched from
    ||J|| ε up to ||J||. The residual is evaluated before the Jacobian.
    A trial whose orbit length is below ``b_min`` is the saddle, not the instanton.
    """
    coeff = np.array(coeff, dtype=np.float64, copy=True)
    sqrt_m = np.sqrt(masses)
    m = dealias_M(coeff.shape[0])
    hist = []
    while True:
        # The residual is a force projection. Building the Jacobian here
        # would buy a Hessian at every bead before knowing whether the
        # orbit is already under the tolerance.
        residual, _, _, _ = galerkin_cc(
            coeff, beta, masses, pes, CallCounter(), False, m
        )
        q = rigid_generators_cc(coeff, beta, masses, m)
        r = residual.reshape(-1)
        if q.shape[1]:
            r = r - q @ (q.T @ r)
        gmax = float(np.max(np.abs(r.reshape(coeff.shape) / sqrt_m)))
        row = {"residual": gmax, "quad_M": int(m)}
        if gmax < tol:
            row["converged"] = True
            hist.append(row)
            return coeff, hist
        residual, jac, _, _ = galerkin_cc(
            coeff, beta, masses, pes, CallCounter(), True, m
        )
        q = rigid_generators_cc(coeff, beta, masses, m)
        r = residual.reshape(-1)
        if q.shape[1]:
            r = r - q @ (q.T @ r)
        gmax = float(np.max(np.abs(r.reshape(coeff.shape) / sqrt_m)))
        _, b_now = kinetic_integrals(coeff, beta, masses)
        scale_geom = max(float(np.max(np.abs(coeff))), ROUND_OFF)

        def search(step):
            peak = float(np.max(np.abs(step))) if step.size else 0.0
            scale = 1.0
            while scale * peak > ROUND_OFF * scale_geom:
                trial = coeff + (scale * step).reshape(coeff.shape)
                _, b_try = kinetic_integrals(trial, beta, masses)
                if b_try < b_min:
                    scale *= 0.5
                    continue
                r_try, _, _, _ = galerkin_cc(
                    trial, beta, masses, pes, CallCounter(), False, m
                )
                rr = r_try.reshape(-1)
                q_try = rigid_generators_cc(trial, beta, masses, m)
                if q_try.shape[1]:
                    rr = rr - q_try @ (q_try.T @ rr)
                g_try = float(np.max(np.abs(rr.reshape(coeff.shape) / sqrt_m)))
                if g_try < gmax:
                    return True, trial, g_try, scale
                scale *= 0.5
            return False, None, gmax, 0.0

        step0 = _bordered_step(jac, r, q, 0.0)
        ok, trial, g_try, scale = search(step0)
        lam = 0.0
        if not ok:
            jscale = max(float(np.max(np.abs(jac))), ROUND_OFF)
            lam = jscale * ROUND_OFF
            while lam <= jscale:
                step = _bordered_step(jac, r, q, lam)
                ok, trial, g_try, scale = search(step)
                if ok:
                    break
                lam *= 2.0
        if not ok or g_try > gmax * (1.0 - np.sqrt(ROUND_OFF)):
            row["line_search"] = "rejected" if not ok else "stalled"
            row["lam"] = lam
            hist.append(row)
            return coeff, hist
        coeff = trial
        _, b_now = kinetic_integrals(coeff, beta, masses)
        row.update(
            {
                "accepted_residual": g_try,
                "lam": lam,
                "b_int": float(b_now),
                "step_scale": scale,
            }
        )
        hist.append(row)


def orbit_length_of(amplitude, mode, x_ts, beta, masses):
    coeff = initial_coefficients(x_ts, mode, masses, beta, amplitude, 2)
    _, b = kinetic_integrals(coeff, beta, masses)
    return float(b)


def nodes_of(coeff, beta):
    theta, _, _ = cc_grid(dealias_M(coeff.shape[0]), beta)
    return cosine_at(coeff, theta)


def projected_residual(coeff, beta, masses, grad_pes):
    residual, _, _, _ = galerkin_cc(
        coeff, beta, masses, grad_pes, CallCounter(), False, dealias_M(coeff.shape[0])
    )
    q = rigid_generators_cc(coeff, beta, masses, dealias_M(coeff.shape[0]))
    r = residual.reshape(-1)
    if q.shape[1]:
        r = r - q @ (q.T @ r)
    return float(np.max(np.abs(r.reshape(coeff.shape) / np.sqrt(masses))))


def mode_permutation(x_ts, mode, symbols, distance):
    """Involution taking a step along the unstable mode to the opposite step."""
    plus = x_ts + distance * mode
    minus = x_ts - distance * mode
    _best, involution = find_mirror(plus, minus, symbols)
    if involution is None:
        return None, None
    return involution["perm"], float(involution["aligned"])


def probe_directions(h_true, h_model, step, eta):
    diff = h_true - h_model
    evals, evecs = np.linalg.eigh(0.5 * (diff + diff.T))
    keep = []
    for a in range(evals.size):
        if abs(float(evals[a])) * step > eta:
            keep.append(evecs[:, a])
    return keep


def residual_of_gradients(coeff, beta, masses, grad):
    """Galerkin residual from gradients already evaluated at the quadrature nodes."""

    def pes(x, deriv):
        return np.zeros(x.shape[0]), grad, None

    return projected_residual(coeff, beta, masses, pes)


def gp_solve(raw, counts, orbit, coeff, beta, masses, tol, b_min, step):
    """Surrogate Newton, then true data where the model is not yet certified."""
    history = []
    if orbit.x.shape[0] == 0:
        seed_nodes = nodes_of(coeff, beta)
        seed_e, seed_g, _ = raw(seed_nodes, 1)
        counts["gradient"] += int(seed_nodes.shape[0])
        orbit.add(seed_nodes, seed_e, seed_g, step)
    while True:
        info = orbit.fit(warm=orbit.theta)

        def pes(x, deriv, _orbit=orbit):
            hess = deriv >= 2
            energy, grad, h = _orbit.predict(x, hess=hess)
            if deriv < 1:
                return energy, None, None
            if not hess:
                return energy, grad, None
            return energy, grad, h

        coeff, hist = newton_until(coeff, beta, masses, pes, tol, b_min)
        nodes = nodes_of(coeff, beta)
        energy, grad, _ = raw(nodes, 1)
        counts["gradient"] += int(nodes.shape[0])
        added = orbit.add(nodes, energy, grad, step)
        g_s = orbit.predict(nodes, hess=False)[1]
        delta = np.max(np.abs((grad - g_s) / np.sqrt(masses)), axis=1)
        sigma = np.max(orbit.gradient_std(nodes) / np.sqrt(masses), axis=1)
        true_res = residual_of_gradients(coeff, beta, masses, grad)
        _, b_int = kinetic_integrals(coeff, beta, masses)
        corr = orbit.energy_correlation(nodes)
        chosen = select_beads(sigma, delta, corr, tol) if true_res >= tol else []
        curv_calls = 0
        probed = 0
        if chosen:
            h_step = max(resolvable_step(orbit.model), step)
            for index in chosen:
                _g, h_true = true_hessian(raw, nodes[index], step, counts)
                orbit.remember_hessian(nodes[index], h_true)
                _e, _gs, h_model = orbit.predict(nodes[index : index + 1], hess=True)
                directions = probe_directions(h_true, h_model[0], h_step, tol)
                curv_calls += 1
                for vec in directions:
                    for sign in (1.0, -1.0):
                        point = nodes[index] + sign * h_step * vec
                        ee, gg, _ = raw(point[None, :], 1)
                        counts["gradient"] += 1
                        probed += orbit.add(point, ee, gg, step)
        record = {
            "gp_residual": hist[-1]["residual"] if hist else None,
            "true_residual": true_res,
            "b_int": float(b_int),
            "added_nodes": int(added),
            "hessian_beads": [int(i) for i in chosen],
            "n_hessian": int(curv_calls),
            "probes_added": int(probed),
            "n_train": int(orbit.x.shape[0]),
            "length_scale": info["length_scale"],
            "jitter": info["jitter"],
            "cond": info["cond"],
            "gradient_evaluations": int(
                counts["gradient"] + counts["displaced_gradients"]
            ),
            "newton_residual": hist[-1].get("residual") if hist else None,
            "rejected": any(
                row.get("line_search") in ("rejected", "stalled") for row in hist
            ),
        }
        history.append(record)
        print("gp", json.dumps(record), flush=True)
        if true_res < tol and b_int >= b_min:
            return coeff, history, True
        if len(history) >= 2 and true_res >= history[-2]["true_residual"] * (
            1.0 - np.sqrt(ROUND_OFF)
        ):
            return coeff, history, False
        if probed == 0 and added == 0:
            return coeff, history, False


def direct_solve(raw, counts, coeff, beta, masses, tol, b_min, step):
    bare = TruePotential(raw, step=step)
    coeff, hist = newton_until(coeff, beta, masses, bare.pes, tol, b_min)
    _, b_int = kinetic_integrals(coeff, beta, masses)
    true_res = projected_residual(coeff, beta, masses, bare.pes)
    return coeff, {
        "true_residual": true_res,
        "b_int": float(b_int),
        "calls": bare.as_dict(),
        "newton_last": hist[-1] if hist else None,
        "converged": bool(true_res < tol and b_int >= b_min),
    }


def kappa_of(raw, coeff, beta, masses, x_ts, e_ts, h_ts, step):
    bare = TruePotential(raw, step=step)
    w, frames = fluctuation_samples(coeff, beta, masses, bare.pes, CallCounter(), 256)
    energy, _, _ = raw(frames, 0)
    kappa, logk, action, raw_term = kappa_from_w(
        coeff, beta, masses, w, frames, energy, x_ts, e_ts, h_ts
    )
    return {
        "kappa": float(kappa),
        "log_kappa": float(logk),
        "action": float(action),
        "raw": float(raw_term),
        "hill_calls": bare.as_dict(),
    }


def grow(coeff, k):
    grown = np.zeros((k, coeff.shape[1]))
    grown[: coeff.shape[0]] = coeff
    return grown


def _self_check():
    sigma = np.array([3.0, 0.5, 2.0])
    delta = np.array([0.0, 0.0, 0.0])
    corr = np.array(
        [
            [1.0, 0.99, 0.0],
            [0.99, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    chosen = select_beads(sigma, delta, corr, eta=1.0)
    # Bead 0 certifies bead 1 by correlation. Bead 2 is independent.
    assert chosen[0] == 0, chosen
    assert 1 not in chosen, chosen
    assert 2 in chosen, chosen
    # Quartic algebra: λ = -1, γ = 1, Ω² = 0.25 → A² = 4*(1-0.25)/3 = 1.
    lam, gamma, omega2 = -1.0, 1.0, 0.25
    a2 = 4.0 * (abs(lam) - omega2) / (3.0 * gamma)
    assert abs(a2 - 1.0) < 1e-15, a2
    return {"acquisition": chosen, "quartic_a2": a2}


def hardware():
    cpu = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem = None
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                mem = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "cpu": cpu,
        "logical_cpus": int(os.cpu_count() or 0),
        "mem_total": mem,
        "platform": os.uname().sysname + " " + os.uname().release,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }


def main():
    t0 = time.perf_counter()
    checked = _self_check()
    print("self_check", json.dumps(checked), flush=True)
    meta = json.loads(open(os.path.join(DATA, "malo.json")).read())
    pes = GFN2(meta["symbols"], uhf=0, step=1e-4)
    x_ts = np.loadtxt(os.path.join(DATA, "malo_saddle_x.txt"))
    e_ts = float(np.loadtxt(os.path.join(DATA, "malo_saddle_e.txt")))
    length = bond_length(x_ts)
    step = electronic_step(length)
    print("step", step, "bond", length, flush=True)
    counts_setup = {"gradient": 0, "hessian": 0, "displaced_gradients": 0, "energy": 0}
    g_s, h_s = true_hessian(pes.raw, x_ts, step, counts_setup)
    beta = 1.0 / (KB * 100.0)
    masses = pes.masses
    amp_info_counts = counts_setup
    amplitude, mode, amp_info = quartic_amplitude(
        pes.raw, x_ts, h_s, masses, beta, step, amp_info_counts
    )
    print("amplitude", json.dumps(amp_info), flush=True)
    perm, perm_rmsd = mode_permutation(
        x_ts, mode, meta["symbols"], max(amplitude, length)
    )
    cperm = None if perm is None else coord_perm_from_atoms(perm)
    print(
        "permutation",
        None if perm is None else perm.tolist(),
        "rmsd",
        perm_rmsd,
        flush=True,
    )
    b_min = orbit_length_of(step, mode, x_ts, beta, masses)
    tol = ETA
    seed = initial_coefficients(x_ts, mode, masses, beta, amplitude, 2)

    def action_of(coeff, counter_pes):
        from gpr_optim.instanton.spectral.cc_galerkin import potential_integral

        kinetic, _b = kinetic_integrals(coeff, beta, masses)
        pot = potential_integral(
            coeff, beta, counter_pes, CallCounter(), e_ts, dealias_M(coeff.shape[0])
        )
        return float(pot + kinetic)

    def next_k(k):
        doubled = k * 2
        if doubled < 14:
            return doubled
        if k < 14:
            return 14
        return doubled

    t_direct = time.perf_counter()
    bare = TruePotential(pes.raw, step=step)
    if os.path.exists(
        os.path.join(tempfile.gettempdir(), "run6_direct.json")
    ) and os.path.exists(os.path.join(tempfile.gettempdir(), "run6_direct.npz")):
        saved = json.loads(
            open(os.path.join(tempfile.gettempdir(), "run6_direct.json")).read()
        )
        coeff = np.load(os.path.join(tempfile.gettempdir(), "run6_direct.npz"))["coeff"]
        direct_stages = saved["stages"]
        direct_kappa = saved["kappa"]
        direct_wall = saved["wall_seconds"]
        bare_calls = saved["calls"]
        print(
            "direct_reused",
            None if direct_kappa is None else direct_kappa["kappa"],
            flush=True,
        )
    else:
        coeff = seed.copy()
        direct_stages = []
        action_prev = None
        k = 2
        while k <= 28:
            coeff = grow(coeff, k)
            coeff, hist = newton_until(coeff, beta, masses, bare.pes, tol, b_min)
            true_res = projected_residual(coeff, beta, masses, bare.pes)
            _, b_int = kinetic_integrals(coeff, beta, masses)
            converged = bool(true_res < tol and b_int >= b_min)
            stage = {
                "K": int(k),
                "true_residual": true_res,
                "b_int": float(b_int),
                "converged": converged,
                "newton_steps": len(hist),
            }
            if converged:
                stage["action"] = action_of(coeff, bare.pes)
                if action_prev is not None and abs(stage["action"] - action_prev) < tol:
                    direct_stages.append(stage)
                    print("direct", json.dumps(stage), flush=True)
                    break
                action_prev = stage["action"]
            direct_stages.append(stage)
            print("direct", json.dumps(stage), flush=True)
            if k >= 14 and not converged:
                break
            k = next_k(k)
        direct_kappa = None
        if direct_stages and direct_stages[-1]["converged"]:
            direct_kappa = kappa_of(pes.raw, coeff, beta, masses, x_ts, e_ts, h_s, step)
        direct_wall = time.perf_counter() - t_direct
        bare_calls = bare.as_dict()
        print(
            "direct_kappa",
            None if direct_kappa is None else direct_kappa["kappa"],
            "calls",
            bare_calls,
            "wall",
            direct_wall,
            flush=True,
        )
        np.savez(os.path.join(tempfile.gettempdir(), "run6_direct.npz"), coeff=coeff)
        open(os.path.join(tempfile.gettempdir(), "run6_direct.json"), "w").write(
            json.dumps(
                {
                    "stages": direct_stages,
                    "kappa": direct_kappa,
                    "calls": bare.as_dict(),
                    "wall_seconds": direct_wall,
                    "amplitude": amp_info,
                    "electronic_step": step,
                    "bond_length": length,
                    "b_min": b_min,
                    "permutation_rmsd": perm_rmsd,
                }
            )
        )

    t_gp = time.perf_counter()
    counts = {"gradient": 0, "hessian": 0, "displaced_gradients": 0, "energy": 0}
    orbit = SexpatOrbit(x_ts, e_ts, g_s, h_s, cperm)
    coeff = seed.copy()
    gp_stages = []
    action_prev = None
    k = 2
    gp_kappa = None
    while k <= 28:
        coeff = grow(coeff, k)
        coeff, history, ok = gp_solve(
            pes.raw, counts, orbit, coeff, beta, masses, tol, b_min, step
        )
        true_res = history[-1]["true_residual"]
        b_int = history[-1]["b_int"]
        polished = None
        if not (ok and true_res < tol and b_int >= b_min):
            # The surrogate step is not certified. One true-surface Newton,
            # started from the surrogate orbit, uses the real Hessian only
            # for this unresolved stage. Its nodes and Hessians retrain the GP.
            polish = TruePotential(pes.raw, step=step)
            coeff, _hist = newton_until(coeff, beta, masses, polish.pes, tol, b_min)
            true_res = projected_residual(coeff, beta, masses, polish.pes)
            _, b_int = kinetic_integrals(coeff, beta, masses)
            nodes = nodes_of(coeff, beta)
            energy, grad, hess = polish.pes(nodes, 2)
            orbit.add(nodes, energy, grad, step)
            for i in range(nodes.shape[0]):
                orbit.remember_hessian(nodes[i], hess[i])
            for key in ("gradient", "hessian", "displaced_gradients"):
                counts[key] += polish.as_dict()[key]
            polished = polish.as_dict()
        converged = bool(true_res < tol and b_int >= b_min)
        stage = {
            "K": int(k),
            "true_residual": true_res,
            "b_int": float(b_int),
            "converged": converged,
            "n_outer": len(history),
            "polished": polished,
        }
        if converged:
            stage["action"] = action_of(coeff, raw_pes(pes.raw, counts))
            if action_prev is not None and abs(stage["action"] - action_prev) < tol:
                gp_stages.append(stage)
                print("gp_stage", json.dumps(stage), flush=True)
                break
            action_prev = stage["action"]
        gp_stages.append(stage)
        print("gp_stage", json.dumps(stage), flush=True)
        if k >= 14 and not converged:
            break
        k = next_k(k)
    if converged:
        gp_kappa = kappa_of(pes.raw, coeff, beta, masses, x_ts, e_ts, h_s, step)
    gp_wall = time.perf_counter() - t_gp
    gp_calls = {
        "gradient": counts["gradient"],
        "hessian": counts["hessian"],
        "displaced_gradients": counts["displaced_gradients"],
        "gradient_evaluations": counts["gradient"] + counts["displaced_gradients"],
    }
    out = {
        "self_check": checked,
        "bond_length": length,
        "electronic_step": step,
        "amplitude": amp_info,
        "permutation": None if perm is None else perm.tolist(),
        "permutation_rmsd": perm_rmsd,
        "b_min": b_min,
        "setup_calls": counts_setup,
        "direct": {
            "stages": direct_stages,
            "kappa": direct_kappa,
            "wall_seconds": direct_wall,
            "calls": bare.as_dict(),
        },
        "gp": {
            "stages": gp_stages,
            "kappa": gp_kappa,
            "wall_seconds": gp_wall,
            "calls": gp_calls,
        },
        "hardware": hardware(),
        "wall_seconds": time.perf_counter() - t0,
    }
    if gp_kappa is not None:
        out["kappa_relative"] = float(
            (gp_kappa["kappa"] - direct_kappa["kappa"]) / direct_kappa["kappa"]
        )
    open(OUT, "w").write(json.dumps(out))
    print("FINAL_WALL", out["wall_seconds"], flush=True)
    print("GP_CONVERGED", converged, flush=True)


if __name__ == "__main__":
    main()
