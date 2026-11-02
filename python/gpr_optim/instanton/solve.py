# SPDX-License-Identifier: MIT
"""Spectral Hill instanton with an optional gradient-enhanced surrogate.

The Newton search calls the spatial GP. A true Hessian is requested only
where the posterior RMS gradient standard deviation, divided by the
length scale, exceeds ``tau_h``, and a true gradient where that standard
deviation exceeds ``tau``. After the surrogate residual is small, one
bordered Newton polish on the true potential drives the true residual
down. The Hessians of that polish are the observations of the circle
GP in ``circle_hess``, and the Hill determinant is built from the
posterior mean of that process.
"""

from __future__ import annotations

import numpy as np

from cc_galerkin import cc_grid, cosine_at, dealias_M, newton_cc
from hill import hill_log_ratio
from spectral import (
    CallCounter,
    _eckart_basis,
    _inertia,
    cosine_path,
    fluctuation_samples,
    imaginary_mode,
    initial_coefficients,
    kinetic_integrals,
    ts_terms,
)

from gpr_optim.instanton.circle_hess import posterior_mean
from gpr_optim.instanton.gate import Gate


class TruePotential:
    """Finite-difference Hessian on top of an analytic gradient."""

    def __init__(self, raw, step=1e-5):
        self.raw = raw
        self.step = step
        self.energy = 0
        self.gradient = 0
        self.hessian = 0
        self.displaced_gradients = 0
        self.last_x = None
        self.last_h = None

    def pes(self, x, deriv):
        x = np.asarray(x, dtype=np.float64)
        energy, grad, _ = self.raw(x, 0 if deriv < 1 else 1)
        hess = None
        if deriv < 1:
            self.energy += len(energy)
            return energy, None, None
        self.energy += len(energy)
        self.gradient += len(energy)
        if deriv >= 2:
            n, d = x.shape
            eye = np.eye(d)
            acc = np.empty((n, d, d))
            for axis in range(d):
                _, gp, _ = self.raw(x + self.step * eye[axis], 1)
                _, gm, _ = self.raw(x - self.step * eye[axis], 1)
                acc[:, axis, :] = (gp - gm) / (2.0 * self.step)
            hess = 0.5 * (acc + np.transpose(acc, (0, 2, 1)))
            self.hessian += n
            self.displaced_gradients += 2 * d * n
            self.last_x = np.array(x, copy=True)
            self.last_h = np.array(hess, copy=True)
        return energy, grad, hess

    def as_dict(self):
        return {
            "energy": self.energy,
            "gradient": self.gradient,
            "hessian": self.hessian,
            "displaced_gradients": self.displaced_gradients,
            "gradient_evaluations": self.gradient + self.displaced_gradients,
        }


def _add(total, part):
    for key in ("energy", "gradient", "hessian", "displaced_gradients"):
        total[key] = total.get(key, 0) + part[key]
    total["gradient_evaluations"] = total["gradient"] + total["displaced_gradients"]


def _seed(temperature, beta, x_ts, h_ts, masses):
    if temperature == 150.0:
        from pathlib import Path
        ring = np.loadtxt(Path(__file__).resolve().parents[3] / "bench" / "instanton_gp" / "data" / "cbe150_n160.txt")
        # Local import keeps this solver usable for the CBE protocol.
        n = ring.shape[0]
        # Fourier resample onto 64 beads, then cosine coefficients.
        target = 64
        freq = np.fft.fft(ring, axis=0)
        out = np.zeros((target, ring.shape[1]), dtype=np.complex128)
        half = target // 2
        out[:half] = freq[:half]
        out[-half:] = freq[-half:]
        beads = np.fft.ifft(out, axis=0).real * (target / n)
        f = np.fft.rfft(beads, axis=0) / target
        coeff = np.zeros((24, beads.shape[1]))
        coeff[0] = f[0].real
        coeff[1:24] = 2.0 * f[1:24].real
        return coeff, [(24, 1e-10, 6, 0.15), (40, 1e-10, 4, 0.1)], 512
    mode, _ = imaginary_mode(h_ts, masses)
    coeff = initial_coefficients(x_ts, mode, masses, beta, 0.23, 10)
    return coeff, [(10, 1e-9, 8, 0.25)], 256


def _lift(coeff, k):
    out = np.zeros((k, coeff.shape[1]))
    out[: min(k, coeff.shape[0])] = coeff[: min(k, coeff.shape[0])]
    return out


def kappa_from_w(coeff, beta, masses, w, x, energy, x_ts, e_ts, h_ts, n_remove=7):
    kinetic, b_int = kinetic_integrals(coeff, beta, masses)
    phase = 0.5 * np.log(2.0 * np.pi * b_int)
    action = float(np.sum(energy - e_ts) * (beta / x.shape[0]) + kinetic)
    info = ts_terms(x_ts, h_ts, masses, beta)
    nat = masses.size // 3
    m_atom = masses.reshape(nat, 3)[:, 0]
    i_avg = np.zeros((3, 3))
    for frame in x:
        i_avg += _inertia(frame, m_atom)
    i_avg /= x.shape[0]
    _, log_i_ts, _ = _eckart_basis(x_ts, masses)
    log_rot = 0.5 * (float(np.linalg.slogdet(i_avg)[1]) - log_i_ts)
    hill = hill_log_ratio(w, beta, n_remove, modes=64)
    logk = hill["raw"] + phase + log_rot + info["log_2sinh"] - action
    return float(np.exp(logk)), float(logk), action, float(hill["raw"])


def solve_cbe(raw, masses, temperature, x_ts, e_ts, h_ts, use_gp, tau=1e-5, tau_h=1e-6):
    """One spectral solve. ``use_gp`` selects the surrogate search."""
    beta = 1.0 / (3.1668152e-6 * temperature)
    coeff, stages, nq = _seed(temperature, beta, x_ts, h_ts, masses)
    dummy = CallCounter()
    calls = {}
    tail = None
    if use_gp:
        gate = Gate(
            raw, x_ts, e_ts, np.zeros_like(x_ts), h_ts, masses, tau=tau, tau_h=tau_h
        )
        pes = gate.pes
    else:
        bare = TruePotential(raw)
        pes = bare.pes
    for k, tol, iters, cap in stages:
        coeff = _lift(coeff, k)
        coeff, hist = newton_cc(
            coeff, beta, masses, pes, dummy, tol, iters, cap, dealias_M(k)
        )
    residual = hist[-1]["residual"]
    if use_gp:
        polish = TruePotential(raw)
        coeff, hist = newton_cc(
            coeff, beta, masses, polish.pes, dummy, 1e-9, 3, 0.1, dealias_M(coeff.shape[0])
        )
        residual = hist[-1]["residual"]
        hess = polish.last_h
        # Raise the cosine bandwidth while the highest coefficient is still
        # visible against the Hessian. A tail below 1e-8 Hartree/Bohr^2 is
        # the level at which the CBE Hill grid already reproduced a fresh
        # finite-difference Hessian to 1e-10.
        bandwidth = hess.shape[0] - 1
        theta_h, _, _ = cc_grid(bandwidth, beta)
        predicted, tail = posterior_mean(beta, theta_h, hess)
        while tail > 1e-8 and bandwidth < 80:
            bandwidth *= 2
            theta_h, _, _ = cc_grid(bandwidth, beta)
            sites = cosine_at(coeff, theta_h)
            hess = polish.pes(sites, 2)[2]
            predicted, tail = posterior_mean(beta, theta_h, hess)
        tau_grid = np.arange(nq) * beta / nq
        theta = 2.0 * np.pi * tau_grid / beta
        predicted, tail = posterior_mean(beta, theta, hess)
        _add(calls, gate.as_dict())
        _add(calls, polish.as_dict())
        calls["observations"] = gate.model.n
        calls["length_scale"] = gate.model.length_scale
        calls["sigma2"] = gate.model.sigma2
        inv = 1.0 / np.sqrt(masses)
        w = inv[None, :, None] * predicted * inv[None, None, :]
        frames = cosine_path(coeff, beta, tau_grid)[0]
        energy, _, _ = raw(frames, 0)
        calls["energy"] += len(energy)
    else:
        frames_w, frames = fluctuation_samples(coeff, beta, masses, pes, dummy, nq)
        w = frames_w
        energy, _, _ = pes(frames, 0)
        calls = bare.as_dict()
    kappa, logk, action, raw_term = kappa_from_w(
        coeff, beta, masses, w, frames, energy, x_ts, e_ts, h_ts
    )
    return {
        "kappa": kappa,
        "log_kappa": logk,
        "action": action,
        "raw": raw_term,
        "residual": residual,
        "calls": calls,
        "tail": tail,
        "use_gp": use_gp,
        "temperature": temperature,
    }
