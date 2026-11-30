#!/usr/bin/env python3
"""One H+CH4 spectral solve, bare and GP-gated, at 300 K or 150 K."""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
SPEC = ROOT / "python" / "gpr_optim" / "instanton" / "spectral"
sys.path.insert(0, str(SPEC))

from gpr_optim.instanton.spectral.cc_galerkin import dealias_M, newton_cc  # noqa: E402
from gpr_optim.instanton.spectral.hill import hill_log_ratio  # noqa: E402
from gpr_optim.instanton.spectral.spectral import (  # noqa: E402
    KB_DEFAULT,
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
from gpr_optim.instanton.gate import Gate  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
LIB = Path(__file__).resolve().parent / "libcbe.so"
AMU = 1822.8885
MASSES = np.repeat(
    np.array([1.00794, 12.0107, 1.00794, 1.00794, 1.00794, 1.00794]) * AMU, 3
)
REF = {300.0: 9.71242073746, 150.0: 93922.5727066}


def load_cbe():
    import ctypes

    lib = ctypes.CDLL(str(LIB))
    lib.cbe_init.restype = None
    lib.cbe_eval.restype = None
    null = os.open(os.devnull, os.O_WRONLY)
    saved, saved2 = os.dup(1), os.dup(2)
    os.dup2(null, 1)
    os.dup2(null, 2)
    lib.cbe_init()
    os.dup2(saved, 1)
    os.dup2(saved2, 2)
    os.close(saved)
    os.close(saved2)
    os.close(null)

    def raw(x, deriv):
        x = np.asarray(x, dtype=np.float64).reshape(-1, 18)
        xf = np.asfortranarray(x.T)
        e = np.zeros(x.shape[0])
        g = np.zeros((18, x.shape[0]), order="F")
        mode = 0 if deriv < 1 else 1
        lib.cbe_eval(
            ctypes.c_int(x.shape[0]),
            xf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            e.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            g.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(mode),
        )
        g = np.ascontiguousarray(g.T)
        if deriv < 2:
            return e, g, None
        return e, g, None

    return raw


def score(coeff, beta, pes, counter, x_ts, e_ts, h_ts, nq):
    kinetic, b_int = kinetic_integrals(coeff, beta, MASSES)
    phase = 0.5 * np.log(2.0 * np.pi * b_int)
    w, x = fluctuation_samples(coeff, beta, MASSES, pes, counter, nq)
    e, _, _ = pes(x, 0)
    counter.add(x.shape[0], 0)
    action = float(np.sum(e - e_ts) * (beta / x.shape[0]) + kinetic)
    info = ts_terms(x_ts, h_ts, MASSES, beta)
    m_atom = MASSES.reshape(6, 3)[:, 0]
    i_avg = np.zeros((3, 3))
    for frame in x:
        i_avg += _inertia(frame, m_atom)
    i_avg /= x.shape[0]
    _, log_i_ts, _ = _eckart_basis(x_ts, MASSES)
    log_rot = 0.5 * (float(np.linalg.slogdet(i_avg)[1]) - log_i_ts)
    h = hill_log_ratio(w, beta, 7, modes=64)
    logk = h["raw"] + phase + log_rot + info["log_2sinh"] - action
    return float(np.exp(logk)), float(logk), action


def cosine_from_samples(x, k):
    n = x.shape[0]
    f = np.fft.rfft(x, axis=0) / n
    c = np.zeros((k, x.shape[1]))
    c[0] = f[0].real
    kk = min(k, f.shape[0])
    if kk > 1:
        c[1:kk] = 2.0 * f[1:kk].real
    return c


def resample_ring(x, n_new):
    n = x.shape[0]
    f = np.fft.fft(x, axis=0)
    out = np.zeros((n_new, x.shape[1]), dtype=np.complex128)
    if n_new >= n:
        h = n // 2
        out[:h] = f[:h]
        out[h] = 0.5 * f[h]
        out[-h] = 0.5 * f[h]
        out[n_new - h + 1 :] = f[h + 1 :]
    else:
        h = n_new // 2
        out[:h] = f[:h]
        out[-h:] = f[-h:]
    return np.fft.ifft(out, axis=0).real * (n_new / n)


def lift(coeff, k):
    out = np.zeros((k, coeff.shape[1]))
    out[: min(k, coeff.shape[0])] = coeff[: min(k, coeff.shape[0])]
    return out


class Bare:
    def __init__(self, raw):
        self.raw = raw
        self.energy = 0
        self.gradient = 0
        self.hessian = 0
        self.displaced_gradients = 0

    def pes(self, x, deriv):
        x = np.asarray(x, dtype=np.float64).reshape(-1, 18)
        e, g, _ = self.raw(x, 1 if deriv >= 1 else 0)
        h = None
        if deriv < 1:
            self.energy += len(e)
            return e, None, None
        self.energy += len(e)
        self.gradient += len(e)
        if deriv >= 2:
            step = 1e-5
            d = x.shape[1]
            eye = np.eye(d)
            acc = np.empty((len(e), d, d))
            for a in range(d):
                _, gp, _ = self.raw(x + step * eye[a], 1)
                _, gm, _ = self.raw(x - step * eye[a], 1)
                acc[:, a, :] = (gp - gm) / (2.0 * step)
            h = 0.5 * (acc + np.transpose(acc, (0, 2, 1)))
            self.hessian += len(e)
            self.displaced_gradients += 2 * d * len(e)
        return e, g, h

    def as_dict(self):
        return {
            "energy": self.energy,
            "gradient": self.gradient,
            "hessian": self.hessian,
            "displaced_gradients": self.displaced_gradients,
            "gradient_evaluations": self.gradient + self.displaced_gradients,
        }


def run(temperature, kind, tau, tau_h):
    raw = load_cbe()
    x_ts = np.loadtxt(DATA / "cbe_saddle_x.txt")
    e_ts = float(np.loadtxt(DATA / "cbe_saddle_e.txt"))
    # The rate uses the Hessian of the analytic gradient, not the stored array.
    step = 1e-5
    eye = np.eye(18)
    cols = []
    for a in range(18):
        _, gp, _ = raw(x_ts[None, :] + step * eye[a], 1)
        _, gm, _ = raw(x_ts[None, :] - step * eye[a], 1)
        cols.append((gp[0] - gm[0]) / (2.0 * step))
    h_ts = np.column_stack(cols)
    h_ts = 0.5 * (h_ts + h_ts.T)
    beta = 1.0 / (KB_DEFAULT * temperature)
    if temperature == 150.0:
        ring = resample_ring(np.loadtxt(DATA / "cbe150_n160.txt"), 64)
        coeff = cosine_from_samples(ring, 24)
        stages = [(24, 1e-10, 6, 0.15), (40, 1e-10, 4, 0.1)]
        nq = 512
    else:
        mode, _ = imaginary_mode(h_ts, MASSES)
        coeff = initial_coefficients(x_ts, mode, MASSES, beta, 0.23, 10)
        stages = [(10, 1e-9, 8, 0.25)]
        nq = 256
    if kind in ("gp", "hybrid"):
        # The stored saddle is stationary; the analytic gradient is measured once.
        e0, g0, _ = raw(x_ts[None, :], 1)
        gate = Gate(raw, x_ts, e0[0], g0[0], h_ts, MASSES, tau=tau, tau_h=tau_h)
        # The one saddle gradient is part of the mean, not a path call.
        gate.energy += 1
        gate.gradient += 1
        pes = gate.pes
        owner = gate
    else:
        owner = Bare(raw)
        pes = owner.pes
    dummy = CallCounter()
    t0 = time.perf_counter()
    from gpr_optim.instanton.spectral.cc_galerkin import cc_grid, cosine_at

    for k, tol, iters, cap in stages:
        coeff = lift(coeff, k) if coeff.shape[0] != k else coeff
        coeff, hist = newton_cc(
            coeff, beta, MASSES, pes, dummy, tol, iters, cap, dealias_M(k)
        )
        residual = hist[-1]["residual"]
    if kind == "hybrid":
        bare = Bare(raw)
        coeff, hist = newton_cc(
            coeff,
            beta,
            MASSES,
            bare.pes,
            dummy,
            1e-9,
            3,
            0.1,
            dealias_M(coeff.shape[0]),
        )
        residual = hist[-1]["residual"]
        gate.energy += bare.energy
        gate.gradient += bare.gradient
        gate.hessian += bare.hessian
        gate.displaced_gradients += bare.displaced_gradients
        print("polish", hist[-1], "hess", bare.hessian)
    if kind == "gp" and os.environ.get("CURVATURE_PROBES") == "1":
        # Pin the residual curvature. Gradient probes sit a finite distance
        # off the orbit along the soft mass-weighted saddle modes, far
        # enough that the squared-exponential sees them and close enough
        # that the secant is the local Hessian.
        theta, _, _ = cc_grid(dealias_M(coeff.shape[0]), beta)
        pts = cosine_at(coeff, theta)
        ev, vec = np.linalg.eigh(gate.h_z)
        order = np.argsort(ev)
        dirs = vec[:, order[:4]]
        delta = 0.35
        shifts = []
        for point in pts:
            for direction in dirs.T:
                step = delta * direction / gate.sqrt_m
                shifts.append(point + step)
                shifts.append(point - step)
        gate.observe(np.vstack(shifts), deriv=1)
    # Score. fluctuation_samples counts through dummy; the owner counts true calls.
    if kind == "gp" and os.environ.get("HESS_CHECK") == "1":
        theta, _, _ = cc_grid(dealias_M(coeff.shape[0]), beta)
        pts = cosine_at(coeff, theta)
        # GP Hessian with the gate forced to predict, then true Hessian.
        gate._disable = False
        _, _, h_gp, std, _ = None, None, None, None, None
        z = gate.to_z(pts)
        _, _, hess_z, std = gate.model.posterior(z, hessian=True, variance=False)
        hz = gate.h_z + hess_z
        h_gp = hz * (gate.sqrt_m[:, None] * gate.sqrt_m[None, :])
        # A second pass through the raw finite difference, not counted as the
        # answer. Use the owner's raw callback.
        step = 1e-5
        eye = np.eye(18)
        acc = np.empty_like(h_gp)
        for a in range(18):
            _, gp, _ = raw(pts + step * eye[a], 1)
            _, gm, _ = raw(pts - step * eye[a], 1)
            acc[:, a, :] = (gp - gm) / (2.0 * step)
        h_true = 0.5 * (acc + np.transpose(acc, (0, 2, 1)))
        num = np.linalg.norm((h_gp - h_true).reshape(len(pts), -1), axis=1)
        den = np.maximum(np.linalg.norm(h_true.reshape(len(pts), -1), axis=1), 1e-12)
        print(
            "hess rel",
            float(num.max()),
            float(np.median(num / den)),
            "std",
            float(np.max(std)) if std is not None else None,
        )
    if kind == "hybrid":
        # True Hessians on the final half-period nodes, trigonometric
        # interpolant on the Hill grid. The search itself used the GP.
        from gpr_optim.instanton.spectral.cc_galerkin import (
            cc_grid,
            cosine_at,
            project_force,
        )

        theta, _, weights = cc_grid(max(dealias_M(coeff.shape[0]), 40), beta)
        pts = cosine_at(coeff, theta)
        step = 1e-5
        eye = np.eye(18)
        acc = np.empty((len(pts), 18, 18))
        for a in range(18):
            _, gp, _ = raw(pts + step * eye[a], 1)
            _, gm, _ = raw(pts - step * eye[a], 1)
            acc[:, a, :] = (gp - gm) / (2 * step)
        h_nodes = 0.5 * (acc + np.transpose(acc, (0, 2, 1)))
        gate.hessian += len(pts)
        gate.displaced_gradients += 2 * 18 * len(pts)
        gate.gradient += len(pts)
        gate.energy += len(pts)
        k_count = theta.size
        kk = np.arange(k_count)
        cos = np.cos(np.outer(theta, kk))
        # project_force weights already include the full-period measure.
        flat = h_nodes.reshape(len(pts), -1)
        coeff_h = project_force(flat, theta, weights, k_count)
        # Evaluate the cosine series on the uniform Hill grid.
        tau = np.arange(nq) * beta / nq
        theta_h = 2.0 * np.pi * tau / beta
        basis = np.cos(np.outer(theta_h, kk))
        # project_force returns int f cos d tau. The series coefficient
        # for k=0 is integ/beta and for k>0 is 2 integ/beta.
        series = coeff_h.copy()
        series[0] /= beta
        series[1:] *= 2.0 / beta
        h_grid = basis @ series
        h_grid = h_grid.reshape(nq, 18, 18)
        recon = (cos @ series).reshape(len(pts), 18, 18)
        print("node recon", float(np.max(np.abs(recon - h_nodes))))
        pick = np.linspace(0, nq - 1, 8).astype(int)
        acc_u = np.empty((len(pick), 18, 18))
        # frames are built just below; sample the same tau here.
        tau_u = np.arange(nq) * beta / nq
        xu = cosine_path(coeff, beta, tau_u)[0][pick]
        for a in range(18):
            _, gp, _ = raw(xu + step * eye[a], 1)
            _, gm, _ = raw(xu - step * eye[a], 1)
            acc_u[:, a, :] = (gp - gm) / (2 * step)
        h_u = 0.5 * (acc_u + np.transpose(acc_u, (0, 2, 1)))
        print("grid abs", float(np.max(np.abs(h_grid[pick] - h_u))))
        inv = 1.0 / np.sqrt(MASSES)
        w = inv[None, :, None] * h_grid * inv[None, None, :]
        kinetic, b_int = kinetic_integrals(coeff, beta, MASSES)
        phase = 0.5 * np.log(2.0 * np.pi * b_int)
        e = gate.true_energies(cosine_path(coeff, beta, tau)[0])
        action = float(np.sum(e - e_ts) * (beta / nq) + kinetic)
        info = ts_terms(x_ts, h_ts, MASSES, beta)
        m_atom = MASSES.reshape(6, 3)[:, 0]
        frames = cosine_path(coeff, beta, tau)[0]
        i_avg = np.zeros((3, 3))
        for frame in frames:
            i_avg += _inertia(frame, m_atom)
        i_avg /= nq
        _, log_i_ts, _ = _eckart_basis(x_ts, MASSES)
        log_rot = 0.5 * (float(np.linalg.slogdet(i_avg)[1]) - log_i_ts)
        hill = hill_log_ratio(w, beta, 7, modes=64)
        logk = hill["raw"] + phase + log_rot + info["log_2sinh"] - action
        kappa = float(np.exp(logk))
        wall = time.perf_counter() - t0
        rel = abs(kappa - REF[temperature]) / REF[temperature]
        print(
            json.dumps(
                {
                    "kind": "hybrid",
                    "kappa": kappa,
                    "rel": rel,
                    "action": action,
                    "calls": gate.as_dict(),
                    "wall_seconds": wall,
                    "residual": residual,
                },
                indent=2,
            )
        )
        return
    kappa, logk, action = score(coeff, beta, pes, dummy, x_ts, e_ts, h_ts, nq)
    wall = time.perf_counter() - t0
    rel = abs(kappa - REF[temperature]) / REF[temperature]
    out = {
        "kind": kind,
        "T": temperature,
        "kappa": kappa,
        "log_kappa": logk,
        "action": action,
        "residual": residual,
        "rel_vs_reference": rel,
        "wall_seconds": wall,
        "calls": owner.as_dict(),
        "dummy_counter": dummy.as_dict(),
    }
    return out


if __name__ == "__main__":
    temperature = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
    kind = sys.argv[2] if len(sys.argv) > 2 else "bare"
    tau = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
    tau_h = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-6
    result = run(temperature, kind, tau, tau_h)
    print(json.dumps(result, indent=2))
