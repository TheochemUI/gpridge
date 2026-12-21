# SPDX-License-Identifier: MIT
"""Fluctuation Hessian as a band-limited Gaussian process on the circle.

The mass-weighted Cartesian Hessian along a cosine instanton is an even
function of the imaginary-time angle. Conditioning a Gaussian process whose
covariance is diagonal in the cosine basis, with infinite prior variance on
modes 0 through M and zero prior variance above that band, on noiseless
samples at the Clenshaw-Curtis nodes θ_j = π j / M, returns the trigonometric
interpolant as the posterior mean. The Hill matrix is built from that mean.
The last retained cosine coefficient is the scale of the omitted tail.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dct

_ANGLE_TOLERANCE = 1e-8


def posterior_mean(beta, theta_query, hessians):
    """hessians (M+1, d, d) at the Clenshaw-Curtis nodes -> values at theta_query.

    Returns the predicted Hessians and the max absolute entry of the highest
    retained cosine coefficient, which is the tail scale of this prior.
    """
    hessians = np.asarray(hessians, dtype=np.float64)
    intervals = hessians.shape[0] - 1
    if intervals < 2:
        raise ValueError("at least three Clenshaw-Curtis samples are required")
    series = dct(hessians, type=1, axis=0) / intervals
    # The constant and Nyquist modes each have twice the interior mode norm.
    series[[0, -1]] *= 0.5
    basis = np.cos(
        np.outer(np.asarray(theta_query, dtype=np.float64), np.arange(intervals + 1))
    )
    predicted = np.einsum("qk,kij->qij", basis, series)
    tail = float(np.max(np.abs(series[-1])))
    return predicted, tail


def _fold(theta):
    """Map an angle to [0, pi]. The Hessian of a cosine orbit is even."""
    th = np.mod(np.asarray(theta, dtype=np.float64), 2.0 * np.pi)
    return np.where(th > np.pi, 2.0 * np.pi - th, th)


class PathHessianGP:
    """Even Gaussian process for the Cartesian Hessian along the orbit.

    The coordinate is cos(theta), so theta and -theta share a row. One
    squared-exponential length scale is shared by every matrix element.
    Predictive variances are the ordinary posterior variances of that kernel.
    """

    def __init__(self, jitter=1e-10):
        self.jitter = float(jitter)
        self.theta = np.zeros(0)
        self.values = np.zeros((0, 0))
        self._ready = False

    @property
    def n(self):
        return int(self.theta.shape[0])

    def add(self, theta, hessians):
        theta = _fold(theta).reshape(-1)
        hess = np.asarray(hessians, dtype=np.float64)
        if hess.ndim == 2:
            hess = hess.reshape(1, hess.shape[0], hess.shape[1])
        flat = hess.reshape(hess.shape[0], -1)
        keep_t = []
        keep_v = []
        for i, th in enumerate(theta):
            if self.n and np.min(np.abs(self.theta - th)) < _ANGLE_TOLERANCE:
                continue
            if keep_t and np.min(np.abs(np.asarray(keep_t) - th)) < _ANGLE_TOLERANCE:
                continue
            keep_t.append(th)
            keep_v.append(flat[i])
        if not keep_t:
            return 0
        block_t = np.asarray(keep_t, dtype=np.float64)
        block_v = np.vstack(keep_v)
        self.theta = np.concatenate([self.theta, block_t]) if self.n else block_t
        if self.values.size == 0:
            self.values = block_v
        else:
            self.values = np.vstack([self.values, block_v])
        self._ready = False
        return block_t.shape[0]

    def _design(self, length):
        c = np.cos(self.theta)
        delta = c[:, None] - c[None, :]
        kern = np.exp(-0.5 * (delta / length) ** 2)
        kern.flat[:: kern.shape[0] + 1] += self.jitter
        return kern

    def _factor_once(self, length):
        kern = self._design(length)
        chol = np.linalg.cholesky(kern)
        alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, self.values))
        return chol, alpha

    def fit(self, grid=None):
        if self.n == 0:
            raise RuntimeError("PathHessianGP.fit: no samples")
        if self.n < 2:
            self.length = 0.5
            self._factor()
            return self.length
        if grid is None:
            grid = np.geomspace(0.05, 1.5, 8)
        best = None
        best_score = -np.inf
        y = self.values
        for ell in grid:
            ell = float(ell)
            if not np.isfinite(ell) or ell <= 0.0:
                continue
            kern = self._design(ell)
            try:
                chol = np.linalg.cholesky(kern)
                # Length 0 makes the kernel diagonal 0/0. dpotrf can return
                # that NaN pivot, and aarch64 dgesv then raises Singular
                # matrix from this solve. Treat it as an unusable length.
                alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y))
            except np.linalg.LinAlgError:
                continue
            quad = np.sum(y * alpha, axis=0)
            logdet = 2.0 * np.sum(np.log(np.diag(chol)))
            sigma2 = np.maximum(quad / self.n, 1e-18)
            score = float(np.sum(-0.5 * self.n * np.log(sigma2) - 0.5 * logdet))
            if np.isfinite(score) and score > best_score:
                best_score = score
                best = ell
        self.length = 0.4 if best is None else best
        self._factor()
        return self.length

    def _factor(self):
        try:
            self._chol, self._alpha = self._factor_once(self.length)
        except np.linalg.LinAlgError:
            # The grid already skipped lengths whose solve raised.
            # The chosen length is factored again here, outside that guard.
            # Retry the documented 0.4 fallback unless that is this length,
            # or there is only one sample (fit uses 0.5 there).
            if self.n < 2 or self.length == 0.4:
                raise
            self.length = 0.4
            self._chol, self._alpha = self._factor_once(self.length)
        # sigma^2 per element, for the predictive variance.
        quad = np.sum(self.values * self._alpha, axis=0)
        self._sigma2 = np.maximum(quad / self.n, 0.0)
        self._ready = True

    def predict(self, theta):
        """Return Hessians (n, d, d) and the RMS posterior std over elements."""
        query = _fold(theta).reshape(-1)
        d = int(round(self.values.shape[1] ** 0.5))
        if not self._ready:
            self.fit()
        if self.n:
            # Use the same equivalence tolerance for queries as for training.
            distances = np.abs(query[:, None] - self.theta)
            nearest = np.argmin(distances, axis=1)
            on_node = distances[np.arange(query.size), nearest] < _ANGLE_TOLERANCE
            query[on_node] = self.theta[nearest[on_node]]
        c_q = np.cos(query)
        c_t = np.cos(self.theta)
        delta = c_q[:, None] - c_t[None, :]
        cross = np.exp(-0.5 * (delta / self.length) ** 2)
        mean = (cross @ self._alpha).reshape(query.shape[0], d, d)
        mean = 0.5 * (mean + np.transpose(mean, (0, 2, 1)))
        # Unit-kernel variance, then scaled by each element's sigma^2.
        solved = np.linalg.solve(self._chol, cross.T)
        var_unit = np.maximum(1.0 - np.sum(solved * solved, axis=0), 0.0)
        var = var_unit[:, None] * self._sigma2[None, :]
        std = np.sqrt(np.mean(var, axis=1))
        return mean, std
