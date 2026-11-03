"""Run 10 surrogate. Mirror-averaged Sexpat posterior Hessians on exact kernels.

Model. The targets are the true energies and gradients less the quadratic
expansion at the saddle (run6_case.taylor). The kernel is
k = exp(-||φ_a - φ_b||^2 / ℓ^2) on inverse-distance features φ, averaged over
the mirror of the unstable mode (run5_case.SexpatForceGP). The posterior-mean
Hessian is run5_case.SexpatForceGP.predict_hessian, unchanged. It
differentiates the posterior-mean gradient defined here.

Kernel. The exponent is not positive, so exp cannot overflow, and below
e^-745 it underflows to zero, the correctly rounded value. The run 5 kernels
clamp the exponent at -80, which replaces those values with e^-80. These
kernels evaluate the exponent as it stands.

Nugget. The factor is of K + jI with the smallest j whose bound on κ_2 is at
most η/u. A Cholesky factor of K + sI that runs to completion satisfies
R^T R = K + sI + ΔK with |ΔK| ≤ γ_{N+1} |R^T| |R| (Higham, Accuracy and
Stability of Numerical Algorithms, 2nd ed., Theorem 10.3). Since
|| |R^T| |R| ||_2 ≤ ||R||_F^2 = tr(R^T R), ||ΔK||_2 ≤ g tr(K + sI) with
g = γ_{N+1} / (1 - γ_{N+1}). So λ_min(K) ≥ -j_pd, j_pd = s + g tr(K + sI),
and with λ_max(K) ≤ ||K||_1, κ_2(K + jI) ≤ (||K||_1 + j) / (j - j_pd). That
bound equals κ = η/u at j = (||K||_1 + κ j_pd) / (κ - 1). A shift below
g tr K cannot shrink j_pd below g tr K, so the trial shift starts there and
doubles until the factor completes. The bound asks only that the factor
complete. For a finite K it does once s is large against ||K||_1, so the
doubling ends. A Gram matrix that is not finite stops the fit.

Length. Type-II maximum likelihood over θ = log ℓ, with σ^2 profiled: f is
minus the log marginal, on the bracket [a, b] of run5_case.distance_scales,
the median nearest-neighbour feature distance to the largest one. Brent's
bounded minimiser (Brent, Algorithms for Minimization without Derivatives,
ch. 5) with xatol = sqrt(ε) stops once its bracket lies within
w(θ) = 2 sqrt(ε) (|θ| + 1/3) of its point, the precision to which the
minimiser of a smooth function is determined (Gill, Murray and Wright,
Practical Optimization, section 8.2.2), and returns a point within w of a
local minimiser. Each end is tested first. If f(b) < f(b - w(b)), the
minimum of the continuous f on [b - w(b), b] is not at b - w(b), so it is a
local minimiser of f on [a, b] within w(b) of b, and b carries Brent's
guarantee. The end a is tested the same way, and of the ends that pass the
lower f is taken. Brent's method runs when neither passes. On a minimum at
an end it closes in by golden-section steps, log((b - a)/w) / log φ of
them, φ the golden ratio. Where f is flat to its rounding error over w,
that error decides the comparison, in the test as in Brent's last steps.
Neither needs a derivative. A forward difference of the likelihood, whose
rounding error grows with its size, does. The model is installed from the
evaluation at the chosen point, not from a further one.

Training set. A geometry within the resolvable step of a training row
replaces that row, geometry and targets together. Run 7 kept the old
geometry and wrote the new targets onto it, a mismatch of up to ||H|| times
the step. A step s moves the features of row i by ||Δφ|| ≤ σ_max(J_i) ||s||
to first order, J_i = ∂φ/∂x at the row, and lowers the energy kernel
between the row and its moved copy by ||Δφ||^2 / ℓ^2 to leading order.
The resolvable step ℓ sqrt(j) / max_i σ_max(J_i), the largest stretch over
the training rows, keeps that change under the nugget j at every row.

Curvature. psb is the symmetric update of least Frobenius change with
B v = y (Powell's symmetric Broyden update; Dennis and Moré, SIAM Rev. 19,
46 (1977), section 7).
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar

from run5_case import (
    SexpatForceGP,
    assemble_joint,
    distance_scales,
    feature_jacobian,
    inverse_distance,
)
from run6_case import taylor

UNIT_ROUNDOFF = 2.0**-53
SQRT_EPS = math.sqrt(2.0**-52)


def kernel_blocks(phi_a, jac_a, phi_b, jac_b, ell):
    """run5_case.kernel_blocks without the exponent clamp."""
    u = phi_a[:, None, :] - phi_b[None, :, :]
    inv = 1.0 / float(ell) ** 2
    k = np.exp(-inv * np.sum(u * u, axis=-1))
    s_a = np.einsum("api,abp->abi", jac_a, u, optimize=True)
    s_b = np.einsum("bpi,abp->abi", jac_b, u, optimize=True)
    p_a = inv * s_a
    p_b = inv * s_b
    dk_a = -2.0 * k[:, :, None] * p_a
    dk_b = 2.0 * k[:, :, None] * p_b
    cross = np.einsum("api,bpj->abij", jac_a, jac_b, optimize=True)
    d2 = k[:, :, None, None] * (
        2.0 * inv * cross - 4.0 * p_a[:, :, :, None] * p_b[:, :, None, :]
    )
    return k, dk_a, dk_b, d2


def predict_from_features(phi_q, jac_q, phi_t, jac_t, alpha, ell):
    """run5_case.predict_from_features without the exponent clamp."""
    u = phi_q[:, None, :] - phi_t[None, :, :]
    inv = 1.0 / float(ell) ** 2
    k = np.exp(-inv * np.sum(u * u, axis=-1))
    s_q = np.einsum("qpi,qtp->qti", jac_q, u, optimize=True)
    s_t = np.einsum("tpi,qtp->qti", jac_t, u, optimize=True)
    p_q = inv * s_q
    p_t = inv * s_t
    dk_q = -2.0 * k[:, :, None] * p_q
    dk_t = 2.0 * k[:, :, None] * p_t
    a_e = alpha[:, 0]
    a_g = alpha[:, 1:]
    energy = k @ a_e + np.einsum("qtj,tj->q", dk_t, a_g, optimize=True)
    grad = np.einsum("qti,t->qi", dk_q, a_e, optimize=True)
    weighted = np.einsum("tpj,tj->tp", jac_t, a_g, optimize=True)
    chained = np.einsum("qpi,tp->qti", jac_q, weighted, optimize=True)
    pdot = np.einsum("qtj,tj->qt", p_t, a_g, optimize=True)
    grad = grad + np.sum(
        k[:, :, None] * (2.0 * inv * chained - 4.0 * p_q * pdot[:, :, None]),
        axis=1,
    )
    return energy, grad


def brent_width(theta):
    """2 tol at θ, the width within which Brent's bounded minimiser stops, with xatol = sqrt(ε)."""
    return 2.0 * SQRT_EPS * (abs(theta) + 1.0 / 3.0)


def resolvable_step(model):
    """ℓ sqrt(j) / max_i σ_max(J_i) over the training rows, in Bohr; see the module docstring."""
    stretch = float(np.max(np.linalg.svd(model._jac, compute_uv=False)[:, 0]))
    return float(model.length_scale * math.sqrt(model.jitter) / stretch)


def psb(b, v, hv):
    """b updated so that b v = hv, for a unit vector v."""
    r = hv - b @ v
    return b + np.outer(r, v) + np.outer(v, r) - float(r @ v) * np.outer(v, v)


class SexpatForceGP10(SexpatForceGP):
    """SexpatForceGP on the exact kernel. predict_hessian is inherited unchanged."""

    def _gram(self, phi, jac, ell):
        k, dk_a, dk_b, d2 = kernel_blocks(phi, jac, phi, jac, ell)
        if self.coord_perm is not None:
            px = self.x[:, self.coord_perm]
            phi_p, pairs_p = inverse_distance(px)
            jac_p = feature_jacobian(px, pairs_p)
            k2, dk_a2, dk_b2, d2_2 = kernel_blocks(phi_p, jac_p, phi, jac, ell)
            dk_a2_x = np.empty_like(dk_a2)
            dk_a2_x[:, :, self.coord_perm] = dk_a2
            d2_x = np.empty_like(d2_2)
            d2_x[:, :, self.coord_perm, :] = d2_2
            k = 0.5 * (k + k2)
            dk_a = 0.5 * (dk_a + dk_a2_x)
            dk_b = 0.5 * (dk_b + dk_b2)
            d2 = 0.5 * (d2 + d2_x)
        return assemble_joint(k, dk_a, dk_b, d2)

    def predict_energy_grad(self, x):
        x = np.asarray(x, dtype=np.float64)
        phi_q, _ = inverse_distance(x)
        jac_q = feature_jacobian(x, self._pairs)
        alpha = self.alpha.reshape(self.x.shape[0], 1 + self.x.shape[1])
        energy, grad = predict_from_features(
            phi_q, jac_q, self._phi, self._jac, alpha, self.length_scale
        )
        if self.coord_perm is None:
            return energy, grad
        px = x[:, self.coord_perm]
        phi_p, _ = inverse_distance(px)
        jac_p = feature_jacobian(px, self._pairs)
        energy2, grad_left = predict_from_features(
            phi_p, jac_p, self._phi, self._jac, alpha, self.length_scale
        )
        grad2 = np.empty_like(grad_left)
        grad2[:, self.coord_perm] = grad_left
        return 0.5 * (energy + energy2), 0.5 * (grad + grad2)


class Orbit10:
    """Training set, nugget and length of the run 10 surrogate."""

    def __init__(self, x0, e0, g0, h0, coord_perm, eta):
        self.x0 = np.asarray(x0, dtype=np.float64)
        self.e0 = float(e0)
        self.g0 = np.asarray(g0, dtype=np.float64)
        self.h0 = np.asarray(h0, dtype=np.float64)
        self.eta = float(eta)
        self.model = SexpatForceGP10(coord_perm=coord_perm)
        self.x = np.zeros((0, self.x0.size))
        self.e = np.zeros(0)
        self.g = np.zeros((0, self.x0.size))
        self.length_searches = []
        self.factorizations = 0
        self.failed_factorizations = 0

    def _targets(self, x, energy, grad):
        eq, gq, _ = taylor(x, self.x0, self.e0, self.g0, self.h0)
        return energy - eq, grad - gq

    def assimilate(self, x, energy, grad, tol):
        """Insert true data. A geometry within ``tol`` of a row replaces that row."""
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.x0.size)
        energy = np.asarray(energy, dtype=np.float64).reshape(-1)
        grad = np.asarray(grad, dtype=np.float64).reshape(-1, self.x0.size)
        er, gr = self._targets(x, energy, grad)
        new = 0
        replaced = 0
        for i in range(x.shape[0]):
            if self.x.shape[0]:
                dist = np.linalg.norm(self.x - x[i], axis=1)
                j = int(np.argmin(dist))
                if dist[j] < tol:
                    self.x[j] = x[i]
                    self.e[j] = er[i]
                    self.g[j] = gr[i]
                    replaced += 1
                    continue
            self.x = np.vstack([self.x, x[i : i + 1]])
            self.e = np.concatenate([self.e, er[i : i + 1]])
            self.g = np.vstack([self.g, gr[i : i + 1]])
            new += 1
        return new, replaced

    def _at_ceiling(self, ell):
        """Log marginal, weights and factor at the condition-ceiling nugget; see the module docstring."""
        self.model.x = self.x
        phi, pairs = inverse_distance(self.x)
        jac = feature_jacobian(self.x, pairs)
        y = np.concatenate([self.e[:, None], self.g], axis=1).reshape(-1)
        k0 = self.model._gram(phi, jac, float(ell))
        k0 = 0.5 * (k0 + k0.T)
        if not np.all(np.isfinite(k0)):
            raise FloatingPointError("the Gram matrix is not finite")
        n = k0.shape[0]
        upper = float(np.max(np.sum(np.abs(k0), axis=0)))
        trace = float(np.trace(k0))
        nu = (n + 1) * UNIT_ROUNDOFF
        gamma = nu / (1.0 - nu)
        g = gamma / (1.0 - gamma)
        shift = g * trace
        while True:
            trial = k0.copy()
            trial.flat[:: n + 1] += shift
            try:
                cho_factor(trial, lower=True, overwrite_a=True, check_finite=False)
                self.factorizations += 1
                break
            except np.linalg.LinAlgError:
                self.failed_factorizations += 1
                shift *= 2.0
        del trial
        j_pd = shift + g * (trace + n * shift)
        kappa = self.eta / UNIT_ROUNDOFF
        jitter = (upper + kappa * j_pd) / (kappa - 1.0)
        k0.flat[:: n + 1] += jitter
        chol = cho_factor(k0, lower=True, overwrite_a=True, check_finite=False)
        self.factorizations += 1
        alpha = cho_solve(chol, y, check_finite=False)
        sigma2 = float(y @ alpha) / y.size
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol[0]))))
        marg = float(
            -0.5 * y.size * (math.log(2.0 * math.pi) + math.log(sigma2) + 1.0)
            - 0.5 * logdet
        )
        cond = (upper + jitter) / (jitter - j_pd)
        return {
            "marg": marg,
            "alpha": alpha,
            "sigma2": sigma2,
            "jitter": float(jitter),
            "cond": float(cond),
            "phi": phi,
            "jac": jac,
            "pairs": pairs,
        }

    def _install(self, got, ell):
        model = self.model
        model.x = self.x
        model.length_scale = float(ell)
        model.alpha = got["alpha"]
        model.sigma2 = got["sigma2"]
        model.jitter = got["jitter"]
        model.log_marginal = got["marg"]
        model.cond = got["cond"]
        model._phi = got["phi"]
        model._jac = got["jac"]
        model._pairs = got["pairs"]

    def search_length(self):
        """Type-II maximum likelihood over log ℓ at the condition-ceiling nugget; see the module docstring."""
        t0 = time.perf_counter()
        f0, x0 = self.factorizations, self.failed_factorizations
        phi, _ = inverse_distance(self.x)
        lo, hi = distance_scales(phi)
        a, b = math.log(lo), math.log(hi)
        seen = {}

        def objective(theta):
            if theta not in seen:
                seen[theta] = self._at_ceiling(math.exp(theta))
            return -seen[theta]["marg"]

        tests = []
        if b - a > 2.0 * max(brent_width(a), brent_width(b)):
            for edge, inner in ((b, b - brent_width(b)), (a, a + brent_width(a))):
                tests.append(
                    {
                        "edge": edge,
                        "inner": inner,
                        "f_edge": objective(edge),
                        "f_inner": objective(inner),
                    }
                )
        passed = [t for t in tests if t["f_edge"] < t["f_inner"]]
        if passed:
            theta = min(passed, key=lambda t: t["f_edge"])["edge"]
            method = "end"
        else:
            res = minimize_scalar(
                objective, bounds=(a, b), method="bounded", options={"xatol": SQRT_EPS}
            )
            theta = float(res.x)
            method = "brent"
        objective(theta)
        self._install(seen[theta], math.exp(theta))
        info = {
            "length_scale": float(self.model.length_scale),
            "bracket": [float(lo), float(hi)],
            "method": method,
            "end_tests": [
                {
                    "edge": math.exp(t["edge"]),
                    "minus_log_marginal_edge": t["f_edge"],
                    "minus_log_marginal_inner": t["f_inner"],
                }
                for t in tests
            ],
            "log_marginal": float(self.model.log_marginal),
            "jitter": float(self.model.jitter),
            "cond": float(self.model.cond),
            "nfev": len(seen),
            "factorizations": self.factorizations - f0,
            "failed_factorizations": self.failed_factorizations - x0,
            "n": int(self.x.shape[0]),
            "seconds": time.perf_counter() - t0,
        }
        self.length_searches.append(info)
        return info
