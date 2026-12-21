# SPDX-License-Identifier: MIT
"""Identity-chart gradient-enhanced squared exponential.

The four blocks are the identity-chart reduction of
``ManifoldEnergyForceKernel::covarianceEntry`` (a = 1/l^2, Jacobian = I):

    EE = k
    EG = k a d_R
    GE = -k a d_L
    GG = k (a t - a^2 d_L d_R)

with k = sigma^2 exp(-a ||delta||^2 / 2) and delta = z_left - z_right.
Internally the coordinate is w = z / l so that a = 1 and the joint
matrix is scaled. The predictive mean does not depend on sigma^2 when
the nugget is a fraction of that matrix. sigma^2 is the maximiser of
the Gaussian marginal likelihood and sets the predictive variance.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _pack(energy, gradient):
    """energy (n,), gradient (n, d) -> (n, 1+d) in w units. Caller scales."""
    return np.concatenate([energy[:, None], gradient], axis=1)


class ManifoldEnergyForce:
    """Zero-mean joint GP on a scalar and its Cartesian gradient.

    Training rows are residual energies and residual gradients in the
    coordinate z. Queries return the posterior mean of the residual, its
    gradient, its Hessian, and the posterior variance of the gradient.
    """

    def __init__(self, dimension, length_scale=1.0, jitter=1e-10):
        self.dimension = int(dimension)
        self.length_scale = float(length_scale)
        self.jitter = float(jitter)
        self.z = np.zeros((0, self.dimension))
        self.energy = np.zeros(0)
        self.gradient = np.zeros((0, self.dimension))
        self._ready = False
        self.sigma2 = 1.0
        self.log_marginal = None

    @property
    def n(self):
        return int(self.z.shape[0])

    def add(self, z, energy, gradient):
        z = np.asarray(z, dtype=np.float64).reshape(-1, self.dimension)
        energy = np.asarray(energy, dtype=np.float64).reshape(-1)
        gradient = np.asarray(gradient, dtype=np.float64).reshape(-1, self.dimension)
        if z.shape[0] != energy.shape[0] or gradient.shape[0] != z.shape[0]:
            raise ValueError("observation batches must match")
        if z.shape[0] == 0:
            return 0
        kept_z, kept_e, kept_g = [], [], []
        for i in range(z.shape[0]):
            if self.n and np.min(np.linalg.norm(self.z - z[i], axis=1)) < 1e-8:
                continue
            if (
                kept_z
                and np.min(np.linalg.norm(np.vstack(kept_z) - z[i], axis=1)) < 1e-8
            ):
                continue
            kept_z.append(z[i])
            kept_e.append(energy[i])
            kept_g.append(gradient[i])
        if not kept_z:
            return 0
        block_z = np.vstack(kept_z)
        block_e = np.asarray(kept_e)
        block_g = np.vstack(kept_g)
        self.z = np.vstack([self.z, block_z]) if self.n else block_z
        self.energy = np.concatenate([self.energy, block_e])
        self.gradient = (
            np.vstack([self.gradient, block_g]) if self.gradient.size else block_g
        )
        self._ready = False
        return block_z.shape[0]

    def _factors(self, length_scale):
        """Unit-magnitude joint factor in w = z/l, and the packed targets."""
        ell = float(length_scale)
        w = self.z / ell
        g_w = self.gradient * ell
        y = _pack(self.energy, g_w).reshape(-1)
        k1 = _joint_unit(w)
        k1.flat[:: k1.shape[0] + 1] += self.jitter
        chol, lower = cho_factor(k1, lower=True, check_finite=False)
        return chol, lower, y, w

    def marginal(self, length_scale):
        """Log marginal likelihood of the stored rows, including dw = l dz."""
        if self.n == 0:
            return -np.inf
        ell = float(length_scale)
        # w = z/ell and log(ell) are undefined for a non-positive length.
        if not np.isfinite(ell) or ell <= 0.0:
            return -np.inf
        chol, lower, y, _ = self._factors(ell)
        alpha = cho_solve((chol, lower), y, check_finite=False)
        quad = float(y @ alpha)
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
        n_obs = y.size
        # Relative nugget: K = sigma^2 K1, optimal sigma^2 = quad/n_obs.
        # Plus the Jacobian of g_w = l g_z, one factor l per gradient row.
        sigma2 = quad / n_obs
        if sigma2 <= 0.0:
            # Exact zero residual: -0.5 n log(sigma2) -> +inf. A negative
            # quadratic form means the factorization failed.
            return float("inf") if quad == 0.0 else -np.inf
        jac = self.n * self.dimension * np.log(ell)
        return float(
            -0.5 * n_obs * np.log(2.0 * np.pi)
            - 0.5 * n_obs * np.log(sigma2)
            - 0.5 * logdet
            - 0.5 * n_obs
            + jac
        )

    def fit_length_scale(self, grid):
        grid = np.asarray(grid, dtype=np.float64)
        scores = np.array([self.marginal(float(ell)) for ell in grid])
        best = int(np.nanargmax(scores))
        ell = float(grid[best])
        # One parabolic step on log ell when the neighbours exist.
        if 0 < best < len(grid) - 1 and np.isfinite(scores[best - 1 : best + 2]).all():
            x = np.log(grid[best - 1 : best + 2])
            y = scores[best - 1 : best + 2]
            denom = (x[0] - x[1]) * (x[0] - x[2]) * (x[1] - x[2])
            if denom != 0.0:
                a = (
                    x[2] * (y[1] - y[0]) + x[1] * (y[0] - y[2]) + x[0] * (y[2] - y[1])
                ) / denom
                b = (
                    x[2] ** 2 * (y[0] - y[1])
                    + x[1] ** 2 * (y[2] - y[0])
                    + x[0] ** 2 * (y[1] - y[2])
                ) / denom
                if a < 0.0:
                    ell = float(np.exp(-b / (2.0 * a)))
                    ell = float(np.clip(ell, grid[0], grid[-1]))
        self.set_length_scale(ell)
        return ell, float(self.log_marginal)

    def set_length_scale(self, length_scale):
        ell = float(length_scale)
        if not np.isfinite(ell) or ell <= 0.0:
            raise ValueError("length_scale must be positive")
        self.length_scale = ell
        if self.n == 0:
            self._ready = False
            return
        # Same length and the same rows: the factor is already the answer.
        if (
            self._ready
            and getattr(self, "_factor_n", -1) == self.n
            and abs(getattr(self, "_factor_ell", 0.0) - self.length_scale)
            <= 1e-15 * self.length_scale
        ):
            return
        chol, lower, y, w = self._factors(self.length_scale)
        alpha = cho_solve((chol, lower), y, check_finite=False)
        quad = float(y @ alpha)
        # The factor already computed is the marginal likelihood. A second
        # call would rebuild K and refactor it.
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
        n_obs = y.size
        jac = self.n * self.dimension * np.log(self.length_scale)
        if quad <= 0.0:
            # Do not evaluate log(0) on an exact zero residual.
            self.sigma2 = 0.0
            self.log_marginal = float("inf") if quad == 0.0 else float("-inf")
        else:
            self.sigma2 = quad / n_obs
            self.log_marginal = float(
                -0.5 * n_obs * np.log(2.0 * np.pi)
                - 0.5 * n_obs * np.log(self.sigma2)
                - 0.5 * logdet
                - 0.5 * n_obs
                + jac
            )
        self._chol = chol
        self._lower = lower
        self._alpha = alpha
        self._w = w
        self._y = y
        self._factor_n = self.n
        self._factor_ell = self.length_scale
        self._ready = True

    def posterior(self, z, hessian=False, variance=False):
        """Return mean, gradient, optional Hessian (n,d,d) and gradient std (n,)."""
        z = np.asarray(z, dtype=np.float64).reshape(-1, self.dimension)
        nq = z.shape[0]
        mean = np.zeros(nq)
        grad = np.zeros((nq, self.dimension))
        hess = np.zeros((nq, self.dimension, self.dimension)) if hessian else None
        std = np.full(nq, np.inf) if variance else None
        if variance:
            # Publish a same-length energy std even when there is nothing to
            # condition on, so callers do not read a stale or missing value.
            self._energy_std = np.full(nq, np.inf)
        if nq == 0 or not self._ready:
            return mean, grad, hess, std
        ell = self.length_scale
        wq = z / ell
        d = self.dimension
        # Cross kernel against training rows, in w.
        delta = wq[:, None, :] - self._w[None, :, :]
        r2 = np.sum(delta * delta, axis=-1)
        k = np.exp(-0.5 * r2)
        # alpha packed (nt, 1+d)
        nt = self.n
        alpha = self._alpha.reshape(nt, 1 + d)
        a_e = alpha[:, 0]
        a_g = alpha[:, 1:]
        # Energy mean.
        # cov(f, dw_j) = k * delta_j
        adot = np.einsum("qtj,tj->qt", delta, a_g)
        mean = k @ a_e + np.sum(k * adot, axis=1)
        # Gradient in w, then divided by ell.
        # d/dw_i (a_e k) = a_e (-k delta_i)
        # d/dw_i (a_j k delta_j) = k (a_i - delta_i (a · delta))
        grad_w = np.einsum("qt,t,qti->qi", k, a_e, -delta)
        grad_w = grad_w + np.einsum("qt,ti->qi", k, a_g)
        grad_w = grad_w - np.einsum("qt,qti,qt->qi", k, delta, adot)
        grad = grad_w / ell
        if hessian:
            # Term a_e * k: H_w,ip = k (delta_i delta_p - delta_ip)
            # summed with a_e.
            ke = k * a_e[None, :]
            hess_w = np.einsum("qt,qti,qtp->qip", ke, delta, delta)
            hess_w -= np.eye(d)[None, :, :] * np.sum(ke, axis=1)[:, None, None]
            # Term gradient weights. Sum_j a_j d^2(k delta_j)/dw_i dw_p
            # = k [(a·delta) (delta_i delta_p - delta_ip) - (delta_i a_p + delta_p a_i)]
            coeff = k * adot
            hess_w += np.einsum("qt,qti,qtp->qip", coeff, delta, delta)
            hess_w -= np.eye(d)[None, :, :] * np.sum(coeff, axis=1)[:, None, None]
            # -k (delta_i a_p + delta_p a_i), summed on training
            mix = np.einsum("qt,qti,tp->qip", k, delta, a_g)
            hess_w -= mix + np.transpose(mix, (0, 2, 1))
            # Each outer product is symmetric in (i, p) in exact arithmetic.
            # In floating point, einsum rounds (w d_i) d_p and (w d_p) d_i
            # apart, and the gap grows with cancellation in the training sum.
            # Average the two triangles before scaling by 1/ell^2. An already
            # symmetric matrix, and the diagonal, are unchanged.
            hess_w = 0.5 * (hess_w + np.transpose(hess_w, (0, 2, 1)))
            hess = hess_w / (ell * ell)
        if variance:
            # One triangular solve for every query gradient channel, and one
            # for the energy channel. The factor is the cached Cholesky.
            nobs = nt * (1 + d)
            eye = np.eye(d)
            cross = np.zeros((nq, d, nobs))
            c_e = np.zeros((nq, nobs))
            for t in range(nt):
                base = t * (1 + d)
                kk = k[:, t]
                dd = delta[:, t, :]
                cross[:, :, base] = -kk[:, None] * dd
                gram = kk[:, None, None] * (
                    eye[None, :, :] - dd[:, :, None] * dd[:, None, :]
                )
                cross[:, :, base + 1 : base + 1 + d] = gram
                c_e[:, base] = kk
                c_e[:, base + 1 : base + 1 + d] = kk[:, None] * dd
            rhs = np.concatenate([cross.reshape(nq * d, nobs).T, c_e.T], axis=1)
            solved = cho_solve((self._chol, self._lower), rhs, check_finite=False)
            gsol = solved[:, : nq * d].T.reshape(nq, d, nobs)
            quad = np.einsum("qdi,qdi->qd", cross, gsol)
            var_w = np.maximum(1.0 - quad, 0.0)
            # K = sigma^2 K1, so the z-gradient std carries sqrt(sigma^2)/ell.
            signal = float(self.sigma2)
            if not np.isfinite(signal) or signal < 0.0:
                signal = 0.0
            std = np.sqrt(signal * np.mean(var_w, axis=1)) / ell
            esol = solved[:, nq * d :].T
            var_e = self.sigma2 * np.maximum(
                1.0 - np.einsum("qi,qi->q", c_e, esol), 0.0
            )
            self._energy_std = np.sqrt(var_e)
        return mean, grad, hess, std


def _joint_unit(w):
    """Joint unit-magnitude covariance of (f, dw) at rows of w. a = 1.

    The blocks are written by dimension, not by training pair, so the
    assembly is a handful of dense slices of the Gram matrix.
    """
    nt, d = w.shape
    delta = w[:, None, :] - w[None, :, :]
    r2 = np.sum(delta * delta, axis=-1)
    kern = np.exp(-0.5 * r2)
    n = nt * (1 + d)
    out = np.zeros((n, n))
    rows = np.arange(nt) * (1 + d)
    out[np.ix_(rows, rows)] = kern
    eye = np.eye(d)
    gram = kern[:, :, None, None] * (
        eye[None, None, :, :] - delta[:, :, :, None] * delta[:, :, None, :]
    )
    for j in range(d):
        block = kern * delta[:, :, j]
        out[np.ix_(rows, rows + 1 + j)] = block
        out[np.ix_(rows + 1 + j, rows)] = -block
        for i in range(d):
            out[np.ix_(rows + 1 + i, rows + 1 + j)] = gram[:, :, i, j]
    return out


def _self_test():
    rng = np.random.default_rng(0)
    d = 3
    model = ManifoldEnergyForce(d, length_scale=0.7, jitter=1e-12)
    z = rng.normal(size=(6, d))
    # A smooth residual the kernel can represent: one bump.
    centre = np.zeros(d)

    def truth(p):
        r2 = np.sum((p - centre) ** 2, axis=-1)
        e = np.exp(-0.5 * r2 / 0.8**2)
        # gradient
        g = e[..., None] * (-(p - centre) / 0.8**2)
        return e, g

    e, g = truth(z)
    model.add(z, e, g)
    model.set_length_scale(0.8)
    # Training rows are interpolated up to the jitter.
    mean, grad, hess, std = model.posterior(z, hessian=True, variance=True)
    err_e = float(np.max(np.abs(mean - e)))
    err_g = float(np.max(np.abs(grad - g)))
    # Analytic Hessian versus a central difference of the predicted gradient.
    step = 1e-5
    q = rng.normal(size=(2, d))
    _, g0, h0, s0 = model.posterior(q, hessian=True, variance=True)
    fd = np.zeros_like(h0)
    for i in range(d):
        plus = q.copy()
        minus = q.copy()
        plus[:, i] += step
        minus[:, i] -= step
        _, gp, _, _ = model.posterior(plus, hessian=False, variance=False)
        _, gm, _, _ = model.posterior(minus, hessian=False, variance=False)
        fd[:, :, i] = (gp - gm) / (2.0 * step)
    err_h = float(np.max(np.abs(fd - h0)))
    # Variance is zero at a training row only up to jitter; away from data it is positive.
    assert err_e < 1e-8, err_e
    assert err_g < 1e-8, err_g
    assert err_h < 1e-6, err_h
    assert np.all(np.isfinite(s0))
    # Marginal likelihood prefers a length near the bump scale over a very short one.
    near = model.marginal(0.8)
    far = model.marginal(0.05)
    assert near > far, (near, far)
    return {"energy": err_e, "gradient": err_g, "hessian": err_h, "std": s0.tolist()}
