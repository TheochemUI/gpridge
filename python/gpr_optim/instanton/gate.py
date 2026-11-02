# SPDX-License-Identifier: MIT
"""Uncertainty gate in front of a potential.

The surrogate is a quadratic mean plus the identity-chart
gradient-enhanced kernel in ``manifold_ef``. The quadratic is the
saddle Taylor polynomial in mass-weighted coordinates,

    V_quad(z) = V(q_s) + g_z · z + z · H_z · z / 2,
    z = M^{1/2} (q - q_s).

The GP is trained on the residual energy and the residual
mass-weighted gradient. A quadrature node is a true potential call
when the posterior RMS standard deviation of that residual gradient
exceeds ``tau``, or, for a Hessian request, when that standard
deviation divided by the length scale exceeds ``tau_h``. The Hill
matrix and the Newton Jacobian use the Hessian of the posterior mean
on the nodes that pass, and the measured Cartesian Hessian on the
nodes that do not.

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
        self.stored_h = []  # parallel to model rows; None or (d, d) Cartesian
        self._disable = False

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

    def _true_hessian(self, x):
        """Central difference of the true gradient. Shifts are displaced calls."""
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.x_s.size)
        energy, grad = self._true_gradient(x)
        n, d = x.shape
        step = self.hess_step
        eye = np.eye(d)
        hess = np.empty((n, d, d))
        # Keep the two shifts along the softest Cartesian direction as
        # extra residual rows. They are already paid for as displacements.
        soft = None
        for a in range(d):
            ep, gp, _ = self.raw(x + step * eye[a], 1)
            em, gm, _ = self.raw(x - step * eye[a], 1)
            hess[:, a, :] = (gp - gm) / (2.0 * step)
            if soft is None:
                soft = (a, ep, gp, em, gm)
        self.displaced_gradients += 2 * d * n
        hess = 0.5 * (hess + np.transpose(hess, (0, 2, 1)))
        self.hessian += n
        return energy, grad, hess, soft

    def _residual(self, z, energy, grad):
        eq, gq = self._quadratic(z)
        g_z = grad / self.sqrt_m
        return energy - eq, g_z - gq

    def _append(self, x, energy, grad, hess=None):
        z = self.to_z(x)
        er, gr = self._residual(z, np.asarray(energy, dtype=np.float64), grad)
        added = 0
        for i in range(z.shape[0]):
            got = self.model.add(z[i : i + 1], er[i : i + 1], gr[i : i + 1])
            if got:
                measured = None if hess is None else np.asarray(hess[i], dtype=np.float64)
                self.stored_h.append(measured)
                added += 1
        if len(self.stored_h) != self.model.n:
            raise RuntimeError("Hessian store drifted from the training rows")
        self._since_length += added
        return added

    def _trim(self):
        overflow = self.model.n - self.budget
        if overflow <= 0:
            return
        self.model.z = np.array(self.model.z[overflow:], copy=True)
        self.model.energy = np.array(self.model.energy[overflow:], copy=True)
        self.model.gradient = np.array(self.model.gradient[overflow:], copy=True)
        del self.stored_h[:overflow]
        self.model._ready = False

    def _fit(self, force_length=False):
        self._trim()
        if self.model.n == 0:
            return
        # The length scale is a property of the residual, not of each new row.
        # Refit it only when the training set doubles. Every other update
        # reuses that scale and refactorizes once.
        refit_length = force_length or self._length_n == 0 or self.model.n >= 2 * max(self._length_n, 1)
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
        """True evaluation, then a refit. Used for the seed design."""
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.x_s.size)
        if deriv >= 2:
            energy, grad, hess, _ = self._true_hessian(x)
            self._append(x, energy, grad, hess)
        else:
            energy, grad = self._true_gradient(x)
            self._append(x, energy, grad, None)
        self._fit()
        return energy, grad

    def _from_model(self, x, deriv):
        z = self.to_z(x)
        hessian = deriv >= 2
        mean, grad_z, hess_z, std = self.model.posterior(z, hessian=hessian, variance=True)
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

    def _overlay_stored(self, x, energy, grad, hess):
        if self.model.n == 0:
            return energy, grad, hess
        z = self.to_z(x)
        dist = np.linalg.norm(self.model.z[:, None, :] - z[None, :, :], axis=-1)
        nearest = np.argmin(dist, axis=0)
        close = dist[nearest, np.arange(z.shape[0])] < 1e-7
        if not np.any(close):
            return energy, grad, hess
        # Stored residual was the training target. Reconstructing from the
        # posterior at a training row is already within the jitter, so the
        # overlay that matters is a measured Hessian.
        if hess is not None:
            for q in np.where(close)[0]:
                measured = self.stored_h[int(nearest[q])]
                if measured is not None:
                    hess[q] = measured
        return energy, grad, hess

    def pes(self, x, deriv):
        """Spectral signature. x (n, d), deriv 0, 1 or 2 -> energy, grad, hess."""
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.x_s.size)
        if self._disable or self.model.n == 0 or not self.model._ready:
            if deriv >= 2:
                energy, grad, hess, _ = self._true_hessian(x)
                self._append(x, energy, grad, hess)
            elif deriv >= 1:
                energy, grad = self._true_gradient(x)
                hess = None
                self._append(x, energy, grad, None)
            else:
                energy, grad, _ = self.raw(x, 0)
                self.energy += len(energy)
                self.true_batches += 1
                hess = None
                # Energy-only rows are not gradient observations.
            self._fit()
            return energy, grad, hess

        if self._disable:
            pass
        energy, grad, hess, std, energy_std = self._from_model(x, max(deriv, 1))
        if deriv < 1:
            unsure = energy_std > self.tau_e
            if np.any(unsure):
                et, _, _ = self.raw(x[unsure], 0)
                self.energy += int(np.sum(unsure))
                self.true_batches += 1
                energy = energy.copy()
                energy[unsure] = et
            return energy, None, None

        need_h = np.zeros(x.shape[0], dtype=bool)
        if deriv >= 2:
            curv = std / max(self.model.length_scale, 1e-8)
            need_h = curv > self.tau_h
        need_g = std > self.tau
        if np.any(need_h):
            et, gt, ht, _ = self._true_hessian(x[need_h])
            self._append(x[need_h], et, gt, ht)
            self._fit()
            energy, grad, hess, std, energy_std = self._from_model(x, deriv)
            # Measured Hessians replace the mean Hessian at those nodes.
            hess = hess.copy()
            hess[need_h] = ht
            energy = energy.copy()
            grad = grad.copy()
            energy[need_h] = et
            grad[need_h] = gt
        need_g = need_g & ~need_h
        if np.any(need_g):
            et, gt = self._true_gradient(x[need_g])
            self._append(x[need_g], et, gt, None)
            self._fit()
            energy, grad, hess, std, energy_std = self._from_model(x, deriv)
            energy = energy.copy()
            grad = grad.copy()
            energy[need_g] = et
            grad[need_g] = gt
            if deriv >= 2 and np.any(need_h):
                hess = hess.copy()
                hess[need_h] = ht
        if deriv < 2:
            hess = None
        energy, grad, hess = self._overlay_stored(x, energy, grad, hess)
        return energy, grad, hess

    def true_energies(self, x):
        energy, _, _ = self.raw(x, 0)
        self.energy += len(energy)
        self.true_batches += 1
        return energy

    def eval(self, u, hessian=False):
        """Bead-solver signature: one array of geometries."""
        energy, grad, hess = self.pes(u, 2 if hessian else 1)
        return energy, grad, hess
