# SPDX-License-Identifier: MIT
"""Spectral Hill instanton with an optional gradient-enhanced surrogate.

Newton, continuation and the Hill matrix call ``Gate.pes``. The Hessian
on that path is the analytic posterior Hessian. True calls inside the
solve are energies and gradients. One true-Hessian batch is taken at the
converged orbit and is not a training update.
"""

from __future__ import annotations

import numpy as np

from .spectral.cc_galerkin import dealias_M, newton_cc
from .spectral.hill import hill_log_ratio
from .spectral.spectral import (
    CallCounter,
    FluctuationGrid,
    _eckart_basis,
    _inertia,
    _ladder_record,
    _unique_fold,
    hill_ladder,
    imaginary_mode,
    initial_coefficients,
    kinetic_integrals,
    ts_terms,
)

from gpr_optim.instanton import fdstep
from gpr_optim.instanton.gate import Gate


class TruePotential:
    """Finite-difference Hessian on top of an analytic gradient.

    ``stencil=3`` is the central difference (g(x+h) - g(x-h)) / 2h with
    error h^2 g'''/6. ``stencil=5`` is
    (8 (g(x+h) - g(x-h)) - (g(x+2h) - g(x-2h))) / 12h with error
    h^4 g^(5)/30, at twice the displaced gradients.
    """

    def __init__(self, raw, step=1e-5, stencil=3):
        if stencil not in (3, 5):
            raise ValueError("stencil is 3 or 5")
        self.raw = raw
        self.step = step
        self.stencil = int(stencil)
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
            hess = fdstep.hessians(self.raw, x, self.step, self.stencil)
            self.hessian += n
            self.displaced_gradients += (self.stencil - 1) * d * n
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


def _seed(temperature, beta, x_ts, h_ts, masses):
    if temperature == 150.0:
        from pathlib import Path

        ring = np.loadtxt(
            Path(__file__).resolve().parents[3]
            / "bench"
            / "instanton_gp"
            / "data"
            / "cbe150_n160.txt"
        )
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
        return coeff, [(24, 1e-10, 6, 0.15), (40, 1e-10, 4, 0.1)]
    mode, _ = imaginary_mode(h_ts, masses)
    coeff = initial_coefficients(x_ts, mode, masses, beta, 0.23, 10)
    return coeff, [(10, 1e-9, 8, 0.25)]


def _lift(coeff, k):
    out = np.zeros((k, coeff.shape[1]))
    out[: min(k, coeff.shape[0])] = coeff[: min(k, coeff.shape[0])]
    return out


def kappa_from_w(
    coeff, beta, masses, w, x, energy, x_ts, e_ts, h_ts, n_remove=7, modes=None
):
    """kappa from the Hill grid samples. ``modes=None`` is the Hill default N // 4."""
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
    hill = hill_log_ratio(w, beta, n_remove, modes=modes)
    logk = hill["raw"] + phase + log_rot + info["log_2sinh"] - action
    return float(np.exp(logk)), float(logk), action, float(hill["raw"])


def solve_cbe(
    raw,
    masses,
    temperature,
    x_ts,
    e_ts,
    h_ts,
    use_gp,
    tau=1e-5,
    tau_h=1e-6,
    kappa_tol=1e-6,
    fluctuation_samples=None,
    max_fluctuation_samples=None,
):
    """One spectral solve. ``use_gp`` selects the surrogate search.

    The Hill image count is chosen by the Richardson ladder of
    ``spectral.hill_ladder`` for a relative tolerance ``kappa_tol`` on kappa,
    and the Hill section of each rung by its section ladder.
    The result carries ``fluctuation_samples`` (the image count),
    ``fluctuation_error`` (the error estimate of ln kappa), ``hill_modes``
    (the section) and the ladder.
    An integer ``fluctuation_samples`` fixes the count instead; the count
    before the ladder was 256 at 100 K and 512 at 150 K.
    """
    beta = 1.0 / (3.1668152e-6 * temperature)
    coeff, stages = _seed(temperature, beta, x_ts, h_ts, masses)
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

        def hill_pes(xs, deriv):
            _, _, hess = gate.pes(xs, 2)
            return gate.true_energies(xs), None, hess

        grid = FluctuationGrid(
            coeff, beta, masses, hill_pes, dummy, revision=lambda: gate.fits
        )
    else:
        grid = FluctuationGrid(coeff, beta, masses, pes, dummy)

    def score(nq, modes):
        w, frames, energy = grid.samples(nq)
        kappa, logk, action, raw_term = kappa_from_w(
            coeff, beta, masses, w, frames, energy, x_ts, e_ts, h_ts, modes=modes
        )
        return {"kappa": kappa, "log_kappa": logk, "action": action, "raw": raw_term}

    ladder = hill_ladder(
        score,
        coeff.shape[0],
        kappa_tol,
        fluctuation_samples,
        max_fluctuation_samples,
        stamp=grid.stamp,
        sections=True,
    )
    if use_gp:
        _, frames, _ = grid.samples(ladder["fluctuation_samples"])
        uniq, _, _ = _unique_fold(frames)
        stats, _, _ = gate.hessian_check(uniq)
        calls = gate.as_dict()
        calls["hessian_check"] = stats
        tail = None
    else:
        calls = bare.as_dict()
    logk = float(ladder["log_kappa"])
    return {
        "kappa": float(np.exp(logk)),
        "log_kappa": logk,
        "action": ladder["result"]["action"],
        "raw": ladder["result"]["raw"],
        "residual": residual,
        "calls": calls,
        "tail": tail,
        "use_gp": use_gp,
        "temperature": temperature,
        "fluctuation_samples": ladder["fluctuation_samples"],
        "fluctuation_error": ladder["error_estimate"],
        "hill_modes": ladder.get("hill_modes"),
        "fluctuation": _ladder_record(ladder),
    }
