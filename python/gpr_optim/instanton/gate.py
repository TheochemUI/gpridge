# SPDX-License-Identifier: MIT
"""Uncertainty gate in front of a potential.

The surrogate is a quadratic mean plus the identity-chart
gradient-enhanced kernel in ``manifold_ef``. The quadratic is the
Taylor polynomial at the expansion point in mass-weighted coordinates,

    V_quad(z) = V(q_s) + g_z · z + z · H_z · z / 2,
    z = M^{1/2} (q - q_s).

The GP is trained on the residual energy and the residual
mass-weighted gradient. Newton, continuation and the Hill matrix see
the posterior mean and its analytic Hessian, the second derivative of
the joint energy-force kernel. A true Hessian is never requested from
``pes``.

A bead is a new training row when the posterior RMS standard deviation
of the residual gradient exceeds ``tau``, or when the mass-weighted
gradient error against a true gradient exceeds ``tau``. ``tau_h`` is
accepted and ignored: curvature is not a reason to call the true Hessian.

``hessian_check`` is the one true-Hessian batch, taken at a converged
orbit and not fed back into the model.

``gradient`` and ``hessian`` follow the spectral call counter: one
geometry, one count, with the finite-difference shifts of a Hessian
kept in ``displaced_gradients`` rather than in ``gradient``.
``gradient_evaluations`` is the sum, every true Cartesian gradient.
"""

from __future__ import annotations

import numpy as np

from gpr_optim.instanton.manifold_ef import ManifoldEnergyForce


class Gate:
    def __init__(
        self,
        raw,
        x_s,
        energy_s,
        gradient_s,
        hessian_s,
        masses,
        tau=1e-6,
        tau_h=1e-8,
        tau_e=1e-9,
        hess_step=1e-5,
        length_grid=None,
        budget=256,
    ):
        masses = np.asarray(masses, dtype=np.float64)
        self.raw = raw
        self.x_s = np.asarray(x_s, dtype=np.float64).reshape(-1)
        self.sqrt_m = np.sqrt(masses)
        self.energy_s = float(energy_s)
        g = np.asarray(gradient_s, dtype=np.float64).reshape(-1)
        h = np.asarray(hessian_s, dtype=np.float64)
        self.g_z = g / self.sqrt_m
        self.h_z = h / (self.sqrt_m[:, None] * self.sqrt_m[None, :])
        self.h_z = 0.5 * (self.h_z + self.h_z.T)
        self.model = ManifoldEnergyForce(masses.size)
        self.tau = float(tau)
        self.tau_h = float(tau_h)
        self.tau_e = float(tau_e)
        self.hess_step = float(hess_step)
        self.length_grid = length_grid
        self.budget = int(budget)
        self.energy = 0
        self.gradient = 0
        self.hessian = 0
        self.displaced_gradients = 0
        self.true_batches = 0
        self.fits = 0
        self._since_length = 0
        self._length_n = 0
        self._disable = False
        self.last_grad_err_max = None
        self.acquired = 0

    def as_dict(self):
        return {
            "energy": self.energy,
            "gradient": self.gradient,
            "hessian": self.hessian,
            "displaced_gradients": self.displaced_gradients,
            "gradient_evaluations": self.gradient + self.displaced_gradients,
            "observations": self.model.n,
            "length_scale": self.model.length_scale if self.model._ready else None,
            "sigma2": self.model.sigma2 if self.model._ready else None,
            "fits": self.fits,
            "true_batches": self.true_batches,
            "acquired": self.acquired,
            "last_grad_err_max": self.last_grad_err_max,
        }

    def to_z(self, x):
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.x_s.size)
        return (x - self.x_s) * self.sqrt_m

    def _quadratic(self, z):
        gz = self.g_z + z @ self.h_z
        energy = (
            self.energy_s
            + z @ self.g_z
            + 0.5 * np.einsum("qi,ij,qj->q", z, self.h_z, z)
        )
        return energy, gz

    def _count_gradient(self, n, displaced=0):
        self.energy += n
        self.gradient += n
        self.displaced_gradients += int(displaced)
        self.true_batches += 1

    def _true_gradient(self, x):
        energy, grad, _ = self.raw(x, 1)
        self._count_gradient(len(energy))
        return energy, grad

    def _residual(self, z, energy, grad):
        eq, gq = self._quadratic(z)
        g_z = grad / self.sqrt_m
        return energy - eq, g_z - gq

    def _append(self, x, energy, grad):
        z = self.to_z(x)
        er, gr = self._residual(z, np.asarray(energy, dtype=np.float64), grad)
        added = self.model.add(z, er, gr)
        self._since_length += added
        self.acquired += added
        return added

    def _trim(self):
        overflow = self.model.n - self.budget
        if overflow <= 0:
            return
        self.model.z = np.array(self.model.z[overflow:], copy=True)
        self.model.energy = np.array(self.model.energy[overflow:], copy=True)
        self.model.gradient = np.array(self.model.gradient[overflow:], copy=True)
        self.model._ready = False

    def _fit(self, force_length=False):
        self._trim()
        if self.model.n == 0:
            return
        # The length scale is a property of the residual, not of each new row.
        # Refit it only when the training set doubles. Every other update
        # reuses that scale and refactorizes once.
        refit_length = (
            force_length
            or self._length_n == 0
            or self.model.n >= 2 * max(self._length_n, 1)
        )
        if refit_length:
            spread = np.sqrt(np.mean(np.sum(self.model.z**2, axis=1)))
            spread = float(max(spread, 1e-2))
            grid = self.length_grid
            if grid is None:
                grid = np.geomspace(max(0.15, 0.2 * spread), max(8.0, 4.0 * spread), 10)
            try:
                self.model.fit_length_scale(grid)
            except np.linalg.LinAlgError:
                self.model.jitter *= 10.0
                self.model.fit_length_scale(grid)
            self._length_n = self.model.n
            self._since_length = 0
        else:
            try:
                self.model.set_length_scale(self.model.length_scale)
            except np.linalg.LinAlgError:
                self.model.jitter *= 10.0
                self.model.set_length_scale(self.model.length_scale)
        self.fits += 1

    def observe(self, x, deriv=1):
        """True energy and gradient, then a refit. Used for the seed design."""
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.x_s.size)
        if deriv < 1:
            energy, _, _ = self.raw(x, 0)
            self.energy += len(energy)
            self.true_batches += 1
            return energy, None
        energy, grad = self._true_gradient(x)
        self._append(x, energy, grad)
        self._fit()
        return energy, grad

    def _from_model(self, x, deriv, variance=True):
        z = self.to_z(x)
        hessian = deriv >= 2
        mean, grad_z, hess_z, std = self.model.posterior(
            z, hessian=hessian, variance=variance
        )
        energy_std = None
        if variance:
            energy_std = np.array(self.model._energy_std, copy=True)
        eq, gq = self._quadratic(z)
        energy = eq + mean
        grad = (gq + grad_z) * self.sqrt_m
        hess = None
        if hessian:
            # H_q = S H_z S, H_z = H_quad + H_residual.
            hz = self.h_z + hess_z
            hess = hz * (self.sqrt_m[:, None] * self.sqrt_m[None, :])
        return energy, grad, hess, std, energy_std

    def _refresh(self, x, energy_t, grad_t, need, deriv):
        added = 0
        if np.any(need):
            added = self._append(x[need], energy_t, grad_t)
            if added:
                self._fit()
        energy, grad, hess, _, _ = self._from_model(x, deriv, variance=False)
        if deriv < 2:
            hess = None
        return energy, grad, hess

    def mean_pes(self, x, deriv):
        """Posterior only. No true-surface call.

        The inner Newton converges on this frozen surface. Training happens
        outside, in the outer residual loop.
        """
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.x_s.size)
        if self.model.n == 0 or not self.model._ready:
            z = self.to_z(x)
            energy, grad_z = self._quadratic(z)
            grad = grad_z * self.sqrt_m
            hess = None
            if deriv >= 2:
                hess = np.broadcast_to(
                    self.h_z * (self.sqrt_m[:, None] * self.sqrt_m[None, :]),
                    (x.shape[0], self.x_s.size, self.x_s.size),
                ).copy()
            if deriv < 1:
                return energy, None, None
            if deriv < 2:
                hess = None
            return energy, grad, hess
        energy, grad, hess, _, _ = self._from_model(x, max(deriv, 0), variance=False)
        if deriv < 1:
            return energy, None, None
        if deriv < 2:
            hess = None
        return energy, grad, hess

    def observe_true(self, x):
        """True energies and gradients at x, then a refit. Returns both."""
        energy, grad, added = self.collect_true(x)
        if added or not self.model._ready:
            self._fit()
        return energy, grad, added

    def collect_true(self, x):
        """True energies and gradients, appended and not yet refit."""
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.x_s.size)
        energy, grad = self._true_gradient(x)
        added = self._append(x, energy, grad)
        return energy, grad, added

    def pes(self, x, deriv):
        """Spectral signature. x (n, d), deriv 0, 1 or 2 -> energy, grad, hess.

        The returned Hessian is always the analytic posterior Hessian.
        """
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.x_s.size)
        if self.model.n == 0 or not self.model._ready:
            if deriv < 1:
                energy, _, _ = self.raw(x, 0)
                self.energy += len(energy)
                self.true_batches += 1
                return energy, None, None
            energy, grad = self._true_gradient(x)
            self._append(x, energy, grad)
            self._fit()
            return self._refresh(
                x, energy, grad, np.zeros(x.shape[0], dtype=bool), deriv
            )

        if deriv < 1:
            energy, _, _, _, energy_std = self._from_model(x, 0, variance=True)
            unsure = energy_std > self.tau_e
            if np.any(unsure):
                et, _, _ = self.raw(x[unsure], 0)
                self.energy += int(np.sum(unsure))
                self.true_batches += 1
                energy = energy.copy()
                energy[unsure] = et
            return energy, None, None

        energy, grad, hess, std, _ = self._from_model(x, max(deriv, 1), variance=True)
        # Every bead the solver visits is a true gradient. The row is kept
        # when the posterior standard deviation or that gradient error crosses tau.
        et, gt = self._true_gradient(x)
        err = np.max(np.abs((gt - grad) / self.sqrt_m), axis=1)
        self.last_grad_err_max = float(np.max(err)) if err.size else None
        need = (std > self.tau) | (err > self.tau)
        if not np.any(need):
            if deriv < 2:
                hess = None
            return energy, grad, hess
        return self._refresh(x, et[need], gt[need], need, deriv)

    def hessian_check(self, x):
        """One true-Hessian batch at a converged orbit. Not a training update.

        The finite-difference shifts are displaced gradient calls. The center
        energy and gradient are not evaluated again. Returns the relative
        Frobenius error of the GP Hessian and both Hessian batches.
        """
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.x_s.size)
        _, _, hess_gp, _, _ = self._from_model(x, 2, variance=False)
        n, d = x.shape
        step = self.hess_step
        eye = np.eye(d)
        true_h = np.empty((n, d, d))
        for axis in range(d):
            _, gp, _ = self.raw(x + step * eye[axis], 1)
            _, gm, _ = self.raw(x - step * eye[axis], 1)
            true_h[:, axis, :] = (gp - gm) / (2.0 * step)
        true_h = 0.5 * (true_h + np.transpose(true_h, (0, 2, 1)))
        self.hessian += n
        self.displaced_gradients += 2 * d * n
        self.true_batches += 1
        rel = np.empty(n)
        for i in range(n):
            den = np.linalg.norm(true_h[i])
            rel[i] = np.linalg.norm(hess_gp[i] - true_h[i]) / max(den, 1e-30)
        stats = {
            "n": int(n),
            "max_rel": float(np.max(rel)),
            "median_rel": float(np.median(rel)),
            "mean_rel": float(np.mean(rel)),
        }
        return stats, true_h, hess_gp

    def true_energies(self, x):
        energy, _, _ = self.raw(x, 0)
        self.energy += len(energy)
        self.true_batches += 1
        return energy

    def eval(self, u, hessian=False):
        """Bead-solver signature: one array of geometries."""
        energy, grad, hess = self.pes(u, 2 if hessian else 1)
        return energy, grad, hess
