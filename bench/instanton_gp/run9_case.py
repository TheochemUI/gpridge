#!/usr/bin/env python3
"""Run 9. The run 8 driver with its logs written to bench/instanton_gp/runs/run9/logs.

Run 8's driver and logs stay as recorded. The text below is the run 8
design that this driver starts from.

Run 8. One Nyquist grid for every mode count, and a Gram that is not rebuilt.

The Hill section keeps Fourier indices |n| <= nq/4. Couplings among them need
the DFT of the Hessian out to the Nyquist frequency nq/2. Retaining every
path mode k < K therefore takes nq = 4K, the same formula at every K.

The joint Gram depends on the geometries and the length, not on the force
values. A Newton step that only replaces targets reuses the Cholesky and
resolves the weights. A step that appends geometries is one factorization at
the length already accepted, not a fresh length search.

Reproduction, one thread, from the repository root:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    NUMEXPR_NUM_THREADS=1 python3 bench/instanton_gp/run9_case.py
"""

from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from scipy.linalg import cho_solve

sys.path[:0] = [
    os.path.join(os.path.dirname(__file__), "..", "..", "python"),
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "python",
        "gpr_optim",
        "instanton",
        "spectral",
    ),
    os.path.dirname(__file__),
]

from gpr_optim.instanton.gfn2 import GFN2  # noqa: E402
from gpr_optim.instanton.solve import TruePotential  # noqa: E402
from run5_case import feature_jacobian, inverse_distance  # noqa: E402
from run7_case import (  # noqa: E402
    ETA,
    Orbit7,
    bond_length,
    calls_of,
    force_gate,
    grow,
    hardware,
    initial_coefficients,
    kinetic_integrals,
    mode_permutation,
    newton_until,
    next_mode,
    nodes_of,
    orbit_length_of,
    projected_residual,
    quartic_amplitude,
    solve_gp,
    tail_bound,
    true_hessian,
    weights_of,
)

# CODATA 2018: k / E_h. Tiesinga, Mohr, Newell, Taylor, Rev. Mod. Phys. 93, 025010 (2021).
KB = 3.166811563e-6
# Higham, Accuracy and Stability of Numerical Algorithms, §2.1.
# Unit roundoff u = 2^{-53}. Machine epsilon ε = 2^{-52} = 2u.
UNIT_ROUNDOFF = 2.0**-53
MACHINE_EPS = 2.0**-52
# Cost backstop on one Hessian quadrature. A 3584-point sample spends about
# 5×10^4 gradients. 2^13 still admits the next doubling and refuses the one after.
NQ_CAP = 8192
# tblite.interface default accuracy is 1.0. test_interface.py checks the
# analytical gradient to this absolute tolerance (Hartree/Bohr).
XTB_GRADIENT_ABS = 1.0e-6
# At accuracy 1.0 the saddle gradient still moves by about 5e-6 when the
# SCC threshold is tightened, and the grid step in ln kappa stays near 2e-5.
# Accuracy 0.01 leaves a sign-changing step near 1e-7. Accuracy 0.001
# brings the same step to about 1e-8.
SCC_ACCURACY = 0.001
LOG = os.path.join(os.path.dirname(__file__), "runs", "run9", "logs", "run.txt")


def say(text):
    print(text, flush=True)
    with open(LOG, "a") as handle:
        handle.write(text + "\n")


def nyquist_nq(k):
    """Hill grid for a path whose cosine degree is below k.

    hill_log_ratio keeps Fourier indices |n| <= nq/4, and those indices
    couple through the DFT of W(tau) out to frequency nq/2. That is the
    Nyquist frequency of the grid. nq/4 >= k puts every retained path mode
    inside the section, so nq = 4k. The same expression at every k.
    """
    nq = 4 * int(k)
    if nq % 2:
        nq += 1
    return nq


class Orbit8(Orbit7):
    """Exact Sexpat factor. Reuse it when the geometries have not changed."""

    def __init__(self, x0, e0, g0, h0, coord_perm):
        super().__init__(x0, e0, g0, h0, coord_perm)
        self._x_bytes = None
        self._x_shape = None
        self.time_fit = 0.0
        self.n_refactor = 0
        self.n_resolve = 0
        self._fit_info = None

    def _remember_x(self):
        self._x_shape = tuple(self.x.shape)
        self._x_bytes = self.x.tobytes()

    def _x_unchanged(self):
        return (
            self._chol is not None
            and self._x_shape == tuple(self.x.shape)
            and self._x_bytes == self.x.tobytes()
        )

    def _at_ceiling(self, ell):
        """Factor at a jitter sufficient for κ_2 ≤ η/u, u = 2^{-53}."""
        self.model.x = self.x
        phi, pairs = inverse_distance(self.x)
        jac = feature_jacobian(self.x, pairs)
        y = np.concatenate([self.e[:, None], self.g], axis=1).reshape(-1)
        k0 = self.model._gram(phi, jac, float(ell))
        k0 = 0.5 * (k0 + k0.T)
        n = k0.shape[0]
        # Machine epsilon, used only as a floor under a vanishing profiled variance.
        from run7_case import ROUND_OFF
        from scipy.linalg import cho_factor

        shift = 0.0
        chol = None
        while True:
            trial = k0.copy()
            if shift:
                trial.flat[:: n + 1] += shift
            try:
                chol, _lower = cho_factor(trial, lower=True, check_finite=False)
                break
            except np.linalg.LinAlgError:
                shift = UNIT_ROUNDOFF if shift == 0.0 else shift * 2.0
                if shift > 1.0 / UNIT_ROUNDOFF:
                    raise
        # ||K||_1 bounds λ_max. A completed Cholesky at `shift` is the
        # evidence used for λ_min ≥ -shift, widened by the Cholesky backward
        # error γ_n ||K||_1 (Higham). The resulting jitter is sufficient for
        # κ_2(K + j I) ≤ η/u. It is not a Rayleigh estimate of λ_min.
        upper = float(np.max(np.sum(np.abs(k0), axis=0)))
        nu = n * UNIT_ROUNDOFF
        gamma = nu / (1.0 - nu)
        j_pd = shift + gamma * upper
        kappa_target = ETA / UNIT_ROUNDOFF
        jitter = (upper + kappa_target * j_pd) / (kappa_target - 1.0)
        jitter = float(max(jitter, UNIT_ROUNDOFF))
        k1 = k0.copy()
        k1.flat[:: n + 1] += jitter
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
        self._chol = chol
        # Sufficient condition number under the 1-norm bound, not a Ritz value.
        cond = (upper + jitter) / max(jitter - j_pd, UNIT_ROUNDOFF)
        return (marg, float(ell), alpha, float(sigma2), k1, jitter), jitter, float(cond)

    def _install(self, ell):
        """One factor at a prescribed length. Used by the local and inducing probes."""
        got, jitter, cond = self._at_ceiling(float(ell))
        marg, ell, alpha, sigma2, k1, _jit = got
        self.model.x = self.x
        self.model.length_scale = float(ell)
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
        from scipy.linalg import cho_factor

        self._chol, _lower = cho_factor(k1, lower=True, check_finite=False)

    def _resolve_alpha(self):
        y = np.concatenate([self.e[:, None], self.g], axis=1).reshape(-1)
        alpha = cho_solve((self._chol, True), y, check_finite=False)
        quad = float(y @ alpha)
        self.model.alpha = alpha
        self.model.sigma2 = quad / max(y.size, 1)
        self.n_resolve += 1

    def fit(self, warm=None):
        t0 = time.perf_counter()
        if self._x_unchanged():
            self._resolve_alpha()
            info = dict(self._fit_info)
            info["refactor"] = False
            info["nfev"] = 0
            self.time_fit += time.perf_counter() - t0
            return info
        if self._fit_info is None:
            info = super().fit(warm=warm)
        else:
            info = self._refit_frozen_length()
        self._remember_x()
        info = dict(info)
        info["refactor"] = True
        self._fit_info = dict(info)
        self.n_refactor += 1
        self.time_fit += time.perf_counter() - t0
        return info

    def _refit_frozen_length(self):
        """One factor at the accepted length.

        A trial length a factor e^{1/2} away is evaluated once. The full
        length search runs only if that trial raises the log marginal by at
        least 1, the Kass–Raftery bare-mention threshold. Otherwise the
        accepted length is still the mode for the new geometries.
        """
        ell = float(self.model.length_scale)
        self._install(ell)
        base = float(self.model.log_marginal)
        best = (base, ell, dict(self._fit_snapshot()))
        for factor in (np.exp(0.5), np.exp(-0.5)):
            self._install(ell * factor)
            marg = float(self.model.log_marginal)
            if marg > best[0]:
                best = (
                    marg,
                    float(self.model.length_scale),
                    dict(self._fit_snapshot()),
                )
        if best[0] - base >= 1.0:
            info = super().fit(warm=self.theta)
            return info
        self._restore(best[2])
        return {
            "length_scale": best[1],
            "jitter": self.model.jitter,
            "sigma2": self.model.sigma2,
            "cond": self.model.cond,
            "nfev": 3,
            "n": int(self.x.shape[0]),
        }

    def _fit_snapshot(self):
        return {
            "ell": self.model.length_scale,
            "alpha": self.model.alpha.copy(),
            "sigma2": self.model.sigma2,
            "jitter": self.model.jitter,
            "k1": self.model._k1,
            "cond": self.model.cond,
            "marg": self.model.log_marginal,
            "chol": self._chol,
            "phi": self.model._phi,
            "jac": self.model._jac,
            "pairs": self.model._pairs,
        }

    def _restore(self, snap):
        self.model.length_scale = snap["ell"]
        self.model.alpha = snap["alpha"]
        self.model.sigma2 = snap["sigma2"]
        self.model.jitter = snap["jitter"]
        self.model._k1 = snap["k1"]
        self.model.cond = snap["cond"]
        self.model.log_marginal = snap["marg"]
        self._chol = snap["chol"]
        self.model._phi = snap["phi"]
        self.model._jac = snap["jac"]
        self.model._pairs = snap["pairs"]
        self.model.x = self.x


def kronecker_error(k1, n, width):
    """Relative error of K_ij,ab ≈ s_ij B_ab with s the energy block and B the first diagonal block.

    A Kronecker product along the bead index would have this shape. The
    residual is the part of the joint Gram that does not factor that way.
    """
    b = k1[:width, :width]
    scale0 = float(b[0, 0]) if abs(b[0, 0]) > 0.0 else 1.0
    approx = np.empty_like(k1)
    for i in range(n):
        for j in range(n):
            sij = float(k1[i * width, j * width])
            approx[i * width : (i + 1) * width, j * width : (j + 1) * width] = b * (
                sij / scale0
            )
    return float(np.linalg.norm(k1 - approx) / max(np.linalg.norm(k1), 1e-30))


def inducing_cover(phi, ell):
    """Greedy cover: every geometry lies within one feature length of an inducing point."""
    n = phi.shape[0]
    chosen = [0]
    covered = np.zeros(n, dtype=bool)
    inv = 1.0 / max(float(ell), 1e-30) ** 2
    while not np.all(covered):
        delta = phi[:, None, :] - phi[None, chosen, :]
        metric = np.sum(delta * delta, axis=-1) * inv
        near = np.exp(-np.minimum(metric, 80.0)).max(axis=1) >= np.exp(-1.0)
        covered |= near
        if np.all(covered):
            break
        # Farthest uncovered geometry from the cover, in feature distance.
        gap = metric.min(axis=1)
        gap[covered] = -1.0
        chosen.append(int(np.argmax(gap)))
        if len(chosen) >= n:
            break
    return chosen


def local_force_error(orbit, x, masses):
    """Max mass-weighted force error of a one-length window against the full posterior."""
    full = orbit.predict(x, hess=False)[1]
    phi_t = orbit.model._phi
    ell = orbit.model.length_scale
    local = np.zeros_like(full)
    windows = []
    for q in range(x.shape[0]):
        phi_q, _ = inverse_distance(x[q : q + 1])
        delta = phi_t - phi_q
        metric = np.sum(delta * delta, axis=-1) / max(ell, 1e-30) ** 2
        corr = np.exp(-np.minimum(metric, 80.0))
        idx = np.flatnonzero(corr >= np.exp(-1.0))
        if idx.size == 0:
            idx = np.array([int(np.argmax(corr))])
        windows.append(int(idx.size))
        sub = Orbit8(orbit.x0, orbit.e0, orbit.g0, orbit.h0, orbit.model.coord_perm)
        sub.x = orbit.x[idx]
        sub.e = orbit.e[idx]
        sub.g = orbit.g[idx]
        sub._install(ell)
        local[q] = sub.predict(x[q : q + 1], hess=False)[1][0]
    err = np.max(np.abs((local - full) / np.sqrt(masses)), axis=1)
    return float(np.max(err)), float(np.mean(windows))


def benchmark(orbit, masses, gate):
    """Time the four Gram strategies on the training set the orbit already holds."""
    n = int(orbit.x.shape[0])
    width = 1 + orbit.x.shape[1]
    y = np.concatenate([orbit.e[:, None], orbit.g], axis=1).reshape(-1)
    t0 = time.perf_counter()
    _got, _j, _c = orbit._at_ceiling(orbit.model.length_scale)
    full_s = time.perf_counter() - t0
    k1 = orbit.model._k1 if orbit.model._k1 is not None else _got[4]
    t1 = time.perf_counter()
    cho_solve((orbit._chol, True), y, check_finite=False)
    resolve_s = time.perf_counter() - t1
    queries = orbit.x[: min(8, n)]
    t2 = time.perf_counter()
    orbit.predict(queries, hess=False)
    full_predict_s = time.perf_counter() - t2
    t3 = time.perf_counter()
    local_err, mean_window = local_force_error(orbit, queries, masses)
    local_s = time.perf_counter() - t3
    cover = inducing_cover(orbit.model._phi, orbit.model.length_scale)
    sub = Orbit8(orbit.x0, orbit.e0, orbit.g0, orbit.h0, orbit.model.coord_perm)
    idx = np.array(cover)
    sub.x = orbit.x[idx]
    sub.e = orbit.e[idx]
    sub.g = orbit.g[idx]
    t4 = time.perf_counter()
    sub._install(orbit.model.length_scale)
    inducing_fit_s = time.perf_counter() - t4
    pred = sub.predict(queries, hess=False)[1]
    full = orbit.predict(queries, hess=False)[1]
    inducing_err = float(np.max(np.abs((pred - full) / np.sqrt(masses))))
    kron = kronecker_error(k1, n, width)
    return {
        "n": n,
        "matrix": int(n * width),
        "full_factor_seconds": full_s,
        "resolve_seconds": resolve_s,
        "full_predict_seconds": full_predict_s,
        "local_window_mean": mean_window,
        "local_seconds": local_s,
        "local_force_error": local_err,
        "local_inside_gate": bool(local_err <= gate),
        "inducing_m": int(len(cover)),
        "inducing_fit_seconds": inducing_fit_s,
        "inducing_force_error": inducing_err,
        "inducing_inside_gate": bool(inducing_err <= gate),
        "kronecker_relative_frob": kron,
        "kronecker_inside_gate": False,
        "gate": gate,
    }


def search_direct(raw, coeff, beta, masses, step, tol, b_min, k_max):
    bare = TruePotential(raw, step=step)
    stages = []
    saved = {}
    k = 2
    while k <= k_max:
        coeff = grow(coeff, k)
        before = bare.as_dict()["gradient_evaluations"]
        t0 = time.perf_counter()
        coeff, hist = newton_until(coeff, beta, masses, bare.pes, tol, b_min)
        elapsed = time.perf_counter() - t0
        true_res = projected_residual(coeff, beta, masses, bare.pes)
        _, b_int = kinetic_integrals(coeff, beta, masses)
        after = bare.as_dict()
        moved = any("accepted_residual" in row for row in hist)
        saved[int(k)] = coeff.copy()
        stage = {
            "K": int(k),
            "true_residual": true_res,
            "b_int": float(b_int),
            "seconds": elapsed,
            "gradient_evaluations": after["gradient_evaluations"],
            "hessian": after["hessian"],
            "rung_gradients": after["gradient_evaluations"] - before,
            "moved": bool(moved),
        }
        stages.append(stage)
        say("direct " + json.dumps(stage))
        if true_res < tol and not moved and k > 2:
            break
        if true_res >= tol and k >= 14:
            break
        k = next_mode(k)
    return saved, stages, bare.as_dict()


def _orbit_factors(coeff, beta, masses, frames, energy, x_ts, e_ts, h_ts):
    """Action, phase and rotation, shared by every Hill section on one sample."""
    from gpr_optim.instanton.spectral.spectral import (
        _eckart_basis,
        _inertia,
        kinetic_integrals as _kin,
        ts_terms,
    )

    kinetic, b_int = _kin(coeff, beta, masses)
    phase = 0.5 * np.log(2.0 * np.pi * b_int)
    action = float(np.sum(energy - e_ts) * (beta / frames.shape[0]) + kinetic)
    info = ts_terms(x_ts, h_ts, masses, beta)
    nat = masses.size // 3
    m_atom = masses.reshape(nat, 3)[:, 0]
    i_avg = np.zeros((3, 3))
    for frame in frames:
        i_avg += _inertia(frame, m_atom)
    i_avg /= frames.shape[0]
    _, log_i_ts, _ = _eckart_basis(x_ts, masses)
    log_rot = 0.5 * (float(np.linalg.slogdet(i_avg)[1]) - log_i_ts)
    return {
        "action": action,
        "phase": float(phase),
        "log_rot": float(log_rot),
        "log_2sinh": float(info["log_2sinh"]),
        "b_int": float(b_int),
    }


def sample_orbit(raw, coeff, beta, masses, step, nq, x_ts, e_ts, h_ts):
    """One quadrature of the Hessian. Every Hill section below reuses it."""
    from gpr_optim.instanton.spectral.spectral import fluctuation_samples
    from gpr_optim.instanton.spectral.spectral import CallCounter

    misses = getattr(raw, "misses", 0)
    t0 = time.perf_counter()
    bare = TruePotential(raw, step=step)
    w, frames = fluctuation_samples(coeff, beta, masses, bare.pes, CallCounter(), nq)
    energy, _, _ = raw(frames, 0)
    factors = _orbit_factors(coeff, beta, masses, frames, energy, x_ts, e_ts, h_ts)
    factors.update(
        {
            "w": w,
            "nq": int(nq),
            "seconds": time.perf_counter() - t0,
            "xtb_gradients": int(getattr(raw, "misses", 0) - misses),
        }
    )
    return factors


def ln_kappa(sample, beta, modes):
    """ln κ for one dense Hill section on a sample already in hand.

    force_dense keeps successive sections nested. The banded Schur path is
    a different approximation, and on this orbit it stopped the differences
    from contracting.
    """
    from gpr_optim.instanton.spectral.hill import hill_log_ratio

    t0 = time.perf_counter()
    # Seven eigenvalues of smallest magnitude: three translations, three
    # rotations, and the imaginary-time translation. The unstable curvature
    # stays in the product.
    hill = hill_log_ratio(sample["w"], beta, 7, modes=int(modes), force_dense=True)
    logk = (
        hill["raw"]
        + sample["phase"]
        + sample["log_rot"]
        + sample["log_2sinh"]
        - sample["action"]
    )
    return {
        "kappa": float(np.exp(logk)),
        "ln": float(logk),
        "modes": int(modes),
        "nq": int(sample["nq"]),
        "det_seconds": time.perf_counter() - t0,
        "action": sample["action"],
        "hill_raw": float(hill["raw"]),
        "hill_tail": float(hill["tail"]),
        "hill_coupling": float(hill["coupling"]),
        "log_rot": float(sample["log_rot"]),
        "phase": float(sample["phase"]),
        "log_2sinh": float(sample["log_2sinh"]),
    }


def kappa_modes(raw, coeff, beta, masses, x_ts, e_ts, h_ts, step, nq, modes):
    """Rate on one grid. ``modes`` is the Hill section, not a hidden constant."""
    sample = sample_orbit(raw, coeff, beta, masses, step, nq, x_ts, e_ts, h_ts)
    row = ln_kappa(sample, beta, modes)
    row["xtb_gradients"] = sample["xtb_gradients"]
    row["seconds"] = sample["seconds"] + row["det_seconds"]
    return row


def kappa_ladder(raw, saved, beta, masses, step, x_ts, e_ts, h_ts, tol):
    """κ(K, nq=4K, modes=K), then one grid doubling at fixed section."""
    rows = []
    kappas = []
    ks = [k for k in (14, 28, 56, 112, 224) if k in saved]
    for k in ks:
        nq = nyquist_nq(k)
        t0 = time.perf_counter()
        kap = kappa_modes(raw, saved[k], beta, masses, x_ts, e_ts, h_ts, step, nq, k)
        row = {
            "K": int(k),
            "nq": nq,
            "modes": int(k),
            "kappa": kap["kappa"],
            "action": kap["action"],
            "seconds": time.perf_counter() - t0,
            "hill_gradients": kap["hill"]["gradient_evaluations"],
        }
        if kappas:
            row["relative_change"] = abs(kap["kappa"] - kappas[-1]) / abs(kap["kappa"])
        kappas.append(kap["kappa"])
        rows.append(row)
        say("kappa " + json.dumps(row))
        if len(kappas) >= 2 and row["relative_change"] < tol:
            break
    last = rows[-1]
    nq2 = 2 * last["nq"]
    t1 = time.perf_counter()
    doubled = kappa_modes(
        raw, saved[last["K"]], beta, masses, x_ts, e_ts, h_ts, step, nq2, last["K"]
    )
    grid_rel = abs(doubled["kappa"] - last["kappa"]) / abs(doubled["kappa"])
    grid = {
        "K": last["K"],
        "nq": nq2,
        "modes": last["K"],
        "kappa": doubled["kappa"],
        "relative_to_nyquist": grid_rel,
        "seconds": time.perf_counter() - t1,
        "hill_gradients": doubled["hill"]["gradient_evaluations"],
        "tail": tail_bound(kappas),
    }
    say("kappa_grid " + json.dumps(grid))
    return rows, grid


def gp_rungs(raw, orbit, coeff, beta, masses, step, tol, b_min, k_max):
    counts = {"gradient": 0, "displaced_gradients": 0, "hessian": 0, "hvp": 0}
    stages = []
    k = 2
    while k <= k_max:
        coeff = grow(coeff, k)
        fit0 = orbit.time_fit
        ref0 = orbit.n_refactor
        res0 = orbit.n_resolve
        t0 = time.perf_counter()
        coeff, history, ok = solve_gp(
            raw, counts, orbit, coeff, beta, masses, step, tol, b_min
        )
        true_res = None
        if history:
            true_res = history[-1].get(
                "trial_residual", history[-1].get("true_residual")
            )
        _, b_int = kinetic_integrals(coeff, beta, masses)
        stage = {
            "K": int(k),
            "true_residual": true_res,
            "b_int": float(b_int),
            "converged": bool(ok and true_res is not None and true_res < tol),
            "seconds": time.perf_counter() - t0,
            "fit_seconds": orbit.time_fit - fit0,
            "refactors": orbit.n_refactor - ref0,
            "resolves": orbit.n_resolve - res0,
            "calls": calls_of(counts),
            "n_train": int(orbit.x.shape[0]),
        }
        stages.append(stage)
        say("gp-stage " + json.dumps(stage))
        if not stage["converged"]:
            break
        k = next_mode(k)
    return coeff, stages, calls_of(counts)


class CachingRaw:
    """Gradient cache keyed by geometry. A doubled quadrature reuses the even points."""

    def __init__(self, raw):
        self.raw = raw
        self.cache = {}
        self.misses = 0
        self.hits = 0

    def __call__(self, x, deriv):
        x = np.asarray(x, dtype=np.float64)
        flat = np.round(x.reshape(x.shape[0], -1), 12)
        want = 0 if int(deriv) < 1 else 1
        energy = np.empty(x.shape[0])
        grad = None if want < 1 else np.empty_like(flat)
        missing = []
        for i in range(x.shape[0]):
            key = flat[i].tobytes()
            hit = self.cache.get((want, key))
            if hit is None and want == 0:
                hit = self.cache.get((1, key))
            if hit is None:
                missing.append(i)
                continue
            self.hits += 1
            energy[i] = hit[0]
            if want >= 1:
                grad[i] = hit[1]
        if missing:
            self.misses += len(missing)
            got_e, got_g, _h = self.raw(x[missing], want)
            for j, i in enumerate(missing):
                gj = None if got_g is None else np.array(got_g[j], copy=True)
                self.cache[(want, flat[i].tobytes())] = (float(got_e[j]), gj)
                energy[i] = float(got_e[j])
                if want >= 1:
                    grad[i] = gj
        if want < 1:
            return energy, None, None
        return energy, grad, None


def _eval_rate(raw, coeff, beta, masses, x_ts, e_ts, h_ts, step, nq, modes):
    misses = getattr(raw, "misses", 0)
    t0 = time.perf_counter()
    kap = kappa_modes(raw, coeff, beta, masses, x_ts, e_ts, h_ts, step, nq, modes)
    spent = getattr(raw, "misses", 0) - misses
    return {
        "kappa": kap["kappa"],
        "ln": kap["ln"],
        "action": kap["action"],
        "seconds": time.perf_counter() - t0,
        "xtb_gradients": int(spent),
        "nq": int(nq),
        "modes": int(modes),
    }


def contraction_tail(values):
    """Remainder from the last two nonzero steps.

    A zero step is the orbit compared with itself and is skipped.
    r is the magnitude ratio. A ratio of 1 or more is not a tail.
    The sign of each step is kept in the log and is not used as r.
    """
    if len(values) < 3:
        return None
    diffs = [values[i] - values[i - 1] for i in range(1, len(values))]
    nonzero = [d for d in diffs if d != 0.0]
    if len(nonzero) < 2:
        return None
    d1 = nonzero[-2]
    d2 = nonzero[-1]
    ratio = abs(d2 / d1)
    if ratio >= 1.0:
        return None
    return float(abs(d2) * ratio / (1.0 - ratio))


def _mode_sweep(sample, beta, path_k, tol):
    """Sections on one fixed quadrature, stopping once the ln-κ tail is under tol."""
    rows = []
    lns = []
    modes = 14
    while 4 * modes <= sample["nq"] and 2 * modes < sample["nq"]:
        row = ln_kappa(sample, beta, modes)
        row["path_K"] = int(path_k)
        lns.append(row["ln"])
        if len(lns) >= 2:
            row["dln"] = abs(lns[-1] - lns[-2])
        row["tail"] = contraction_tail(lns)
        row["sample_seconds"] = sample["seconds"]
        row["xtb_gradients"] = sample["xtb_gradients"]
        say("hill " + json.dumps(row))
        rows.append(row)
        if row["tail"] is not None and row["tail"] < tol:
            break
        modes *= 2
    return rows


def hill_until(
    raw,
    coeff,
    beta,
    masses,
    x_ts,
    e_ts,
    h_ts,
    step,
    tol,
    modes_min=14,
    seed_lns=None,
    nq_min=None,
):
    """Double the grid, and on each grid double the section.

    A grid is kept once its finest resolved section has a mode tail under
    ``tol``. The published rate is the last such grid whose contraction
    against the two coarser grids has remainder under ``tol``.
    """
    k_path = int(coeff.shape[0])
    nq = nyquist_nq(max(14, int(modes_min)))
    if nq_min is not None:
        nq = max(int(nq), int(nq_min))
    rows = []
    section_lns = [] if seed_lns is None else [float(v) for v in seed_lns]
    nq_at_sign = None
    while nq <= NQ_CAP:
        sample = sample_orbit(raw, coeff, beta, masses, step, nq, x_ts, e_ts, h_ts)
        say(
            "sample "
            + json.dumps(
                {
                    "nq": int(nq),
                    "seconds": sample["seconds"],
                    "xtb_gradients": sample["xtb_gradients"],
                    "path_K": k_path,
                }
            )
        )
        swept = _mode_sweep(sample, beta, k_path, tol)
        rows.extend(swept)
        if not swept or swept[-1]["tail"] is None or swept[-1]["tail"] >= tol:
            nq *= 2
            continue
        section_lns.append(swept[-1]["ln"])
        signed = None if len(section_lns) < 2 else section_lns[-1] - section_lns[-2]
        dln = None if signed is None else abs(signed)
        if len(section_lns) >= 3:
            prev = section_lns[-2] - section_lns[-3]
            if prev * signed < 0.0 and nq_at_sign is None:
                nq_at_sign = int(nq)
        grid_tail = contraction_tail(section_lns)
        say(
            "hill_grid "
            + json.dumps(
                {
                    "modes": swept[-1]["modes"],
                    "nq": int(nq),
                    "kappa": swept[-1]["kappa"],
                    "dln": dln,
                    "signed_dln": signed,
                    "grid_tail": grid_tail,
                    "sign_change": nq_at_sign is not None,
                    "path_K": k_path,
                }
            )
        )
        ready = (
            grid_tail is not None and grid_tail < tol and dln is not None and dln < tol
        )
        # A sign change is a noise floor. One finer grid confirms it.
        needs_confirm = nq_at_sign is not None and int(nq) < 2 * nq_at_sign
        if ready and not needs_confirm:
            accepted = dict(swept[-1])
            accepted["grid_dln"] = dln
            accepted["grid_tail"] = grid_tail
            accepted["grid_nq"] = int(nq)
            accepted["grid_lns"] = list(section_lns)
            accepted["sign_change"] = nq_at_sign is not None
            return accepted, rows
        nq *= 2
    raise RuntimeError("Hill cutoff did not meet the ln-kappa bar")


def path_until(
    raw, saved, beta, masses, x_ts, e_ts, h_ts, step, modes, nq, tol, b_min, k_max
):
    """Path degrees at one Hill cutoff, extended until the ln-κ tail is under tol."""
    keys = sorted(int(k) for k in saved if int(k) >= 14)
    coeff = saved[keys[-1]]
    lns = []
    rows = []
    for k in keys:
        row = _eval_rate(raw, saved[k], beta, masses, x_ts, e_ts, h_ts, step, nq, modes)
        row["path_K"] = int(k)
        lns.append(row["ln"])
        if len(lns) >= 2:
            row["dln"] = abs(lns[-1] - lns[-2])
        row["tail"] = contraction_tail(lns)
        rows.append(row)
        say("path " + json.dumps(row))
    bare = TruePotential(raw, step=step)
    while rows[-1]["tail"] is None or rows[-1]["tail"] >= tol:
        k = next_mode(int(coeff.shape[0]))
        # Same Matsubara ceiling as the direct search: ω_k^2 above ||H||/η
        # cannot move ln κ by η. There is no separate degree cap.
        if k > k_max:
            raise RuntimeError("path degree did not meet the ln-kappa bar")
        coeff = grow(np.array(coeff, copy=True), k)
        misses = raw.misses
        t0 = time.perf_counter()
        coeff, _hist = newton_until(coeff, beta, masses, bare.pes, ETA, b_min)
        newton_s = time.perf_counter() - t0
        newton_xtb = int(raw.misses - misses)
        row = _eval_rate(raw, coeff, beta, masses, x_ts, e_ts, h_ts, step, nq, modes)
        row["path_K"] = int(k)
        row["newton_seconds"] = newton_s
        row["newton_xtb"] = newton_xtb
        lns.append(row["ln"])
        row["dln"] = abs(lns[-1] - lns[-2])
        row["tail"] = contraction_tail(lns)
        rows.append(row)
        saved[int(k)] = np.array(coeff, copy=True)
        say("path " + json.dumps(row))
    return rows, coeff


def _half_width(path_rows):
    """(κ_high − κ_low) / (2 κ_mid) for the last two distinct path rates."""
    distinct = []
    for row in path_rows:
        if not distinct or row["kappa"] != distinct[-1]["kappa"]:
            distinct.append(row)
    if len(distinct) < 2:
        return None
    a = distinct[-2]["kappa"]
    b = distinct[-1]["kappa"]
    return abs(a - b) / abs(a + b)


def certify_rate(raw, saved, beta, masses, x_ts, e_ts, h_ts, step, tol, b_min, k_max):
    """Rate whose ln-κ remainder is at most the half-width of the path enclosure.

    ``tol`` is only the doubling floor (the Newton residual tolerance).
    The acceptance bar is the half-width, computed the same way as the
    150 K and 300 K reference ladders.
    """
    cached = CachingRaw(raw)
    k_path = max(int(k) for k in saved if int(k) >= 14)
    coeff = saved[k_path]
    accepted, hill_rows = hill_until(
        cached, coeff, beta, masses, x_ts, e_ts, h_ts, step, tol
    )
    path_modes = int(accepted["modes"])
    path_nq = nyquist_nq(path_modes)
    path_rows, coeff = path_until(
        cached,
        saved,
        beta,
        masses,
        x_ts,
        e_ts,
        h_ts,
        step,
        path_modes,
        path_nq,
        tol,
        b_min,
        k_max,
    )
    if int(coeff.shape[0]) != k_path:
        accepted, hill_rows = hill_until(
            cached, coeff, beta, masses, x_ts, e_ts, h_ts, step, tol
        )
        path_modes = int(accepted["modes"])
        path_rows, coeff = path_until(
            cached,
            saved,
            beta,
            masses,
            x_ts,
            e_ts,
            h_ts,
            step,
            path_modes,
            nyquist_nq(path_modes),
            tol,
            b_min,
            k_max,
        )
    ln_sum = float(accepted["tail"] + accepted["grid_tail"] + path_rows[-1]["tail"])
    half_width = _half_width(path_rows)
    bar = half_width if half_width is not None else tol
    while ln_sum > bar:
        nxt = int(accepted["grid_nq"]) * 2
        if nxt > NQ_CAP:
            break
        accepted, more = hill_until(
            cached,
            coeff,
            beta,
            masses,
            x_ts,
            e_ts,
            h_ts,
            step,
            tol,
            nq_min=nxt,
            seed_lns=accepted.get("grid_lns"),
        )
        hill_rows.extend(more)
        path_modes = int(accepted["modes"])
        path_rows, coeff = path_until(
            cached,
            saved,
            beta,
            masses,
            x_ts,
            e_ts,
            h_ts,
            step,
            path_modes,
            nyquist_nq(path_modes),
            tol,
            b_min,
            k_max,
        )
        ln_sum = float(accepted["tail"] + accepted["grid_tail"] + path_rows[-1]["tail"])
        half_width = _half_width(path_rows)
        bar = half_width if half_width is not None else tol
    if ln_sum > bar:
        raise RuntimeError("ln-kappa remainder is above the half-width")
    rel = float(np.expm1(ln_sum))
    return {
        "kappa": accepted["kappa"],
        "ln": accepted["ln"],
        "rel": rel,
        "ln_sum": ln_sum,
        "modes": int(accepted["modes"]),
        "nq": int(accepted["nq"]),
        "hill_tail": accepted["tail"],
        "grid_dln": accepted["grid_dln"],
        "grid_tail": accepted["grid_tail"],
        "grid_nq": int(accepted["grid_nq"]),
        "path_K": int(path_rows[-1]["path_K"]),
        "path_tail": path_rows[-1]["tail"],
        "half_width": half_width,
        "bar": bar,
        "pass": bool(ln_sum <= bar),
        "hill_rows": hill_rows,
        "path_rows": path_rows,
        "xtb_gradients": int(cached.misses),
        "cache_hits": int(cached.hits),
    }


def _self_check():
    assert MACHINE_EPS == 2.0 * UNIT_ROUNDOFF
    assert nyquist_nq(14) == 56
    assert nyquist_nq(112) == 448
    from run5_case import kernel_blocks
    from run7_case import _component_quadratic

    rng = np.random.default_rng(0)
    phi = rng.normal(size=(3, 4))
    jac = rng.normal(size=(3, 4, 2))
    wc = rng.normal(size=(3, 2))
    inv_m = np.array([0.4, 1.7])
    ell = 0.8
    got = _component_quadratic(phi, jac, wc, inv_m, ell)
    _k, _a, _b, d2 = kernel_blocks(phi, jac, phi, jac, ell)
    for mode in range(2):
        for comp in range(2):
            q = wc[:, mode] * inv_m[comp]
            ref = float(q @ d2[:, :, comp, comp] @ q)
            assert abs(got[mode, comp] - ref) <= 1e-8 * max(1.0, abs(ref))
    # A rank-1 Gram factors; a Kronecker model of a genuinely separable matrix has no error.
    width = 2
    s = np.array([[1.0, 0.2], [0.2, 1.0]])
    b = np.array([[1.0, 0.0], [0.0, 0.5]])
    k = np.zeros((4, 4))
    for i in range(2):
        for j in range(2):
            k[i * width : (i + 1) * width, j * width : (j + 1) * width] = s[i, j] * b
    err = kronecker_error(k, 2, width)
    assert err < 1e-12, err
    return {"nyquist_112": nyquist_nq(112), "kronecker_separable": err}


def main():
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    open(LOG, "w").write("")
    # solve_gp calls run7.say. Point that printer at this run's log.
    import run7_case

    run7_case.say = say
    checked = _self_check()
    say("self_check " + json.dumps(checked))
    meta = json.loads(
        open(os.path.join(os.path.dirname(__file__), "data", "malo.json")).read()
    )
    x_ts = np.loadtxt(
        os.path.join(os.path.dirname(__file__), "data", "malo_saddle_x.txt")
    )
    e_ts = float(
        np.loadtxt(os.path.join(os.path.dirname(__file__), "data", "malo_saddle_e.txt"))
    )
    length = bond_length(x_ts)
    # Provisional step from |∂^4 E| ~ 1 Eh / L^4 and the tblite gradient check.
    step0 = (3.0 * XTB_GRADIENT_ABS * length**4) ** (1.0 / 3.0)
    pes = GFN2(meta["symbols"], uhf=0, step=step0, accuracy=SCC_ACCURACY)
    setup = {"gradient": 0, "hessian": 0, "displaced_gradients": 0, "hvp": 0}
    g_s, h_s = true_hessian(pes.raw, x_ts, step0, setup)
    hess_norm = float(np.linalg.norm(h_s, ord=2))
    # |∂³g| ~ ||H|| / L^2 once the saddle Hessian is known.
    step = (3.0 * XTB_GRADIENT_ABS * length**2 / hess_norm) ** (1.0 / 3.0)
    pes.step = step
    # The saddle curvature used below is evaluated at this step.
    g_s, h_s = true_hessian(pes.raw, x_ts, step, setup)
    hess_norm = float(np.linalg.norm(h_s, ord=2))
    beta = 1.0 / (KB * 100.0)
    masses = pes.masses
    amplitude, mode, amp_info = quartic_amplitude(
        pes.raw, x_ts, h_s, masses, beta, step, setup
    )
    from run5_case import coord_perm_from_atoms as perm_of

    perm, perm_rmsd = mode_permutation(
        x_ts, mode, meta["symbols"], max(amplitude, length)
    )
    cperm = None if perm is None else perm_of(perm)
    b_min = orbit_length_of(step, mode, x_ts, beta, masses)
    seed = initial_coefficients(x_ts, mode, masses, beta, amplitude, 2)
    scc_rows = []
    for acc in (1.0, 0.1, 0.01, 0.001):
        probe_pes = GFN2(meta["symbols"], uhf=0, accuracy=acc)
        _e, g_acc, _h = probe_pes.raw(x_ts.reshape(1, -1), 1)
        scc_rows.append({"accuracy": acc, "grad_norm": float(np.linalg.norm(g_acc))})
    say("scc " + json.dumps(scc_rows))
    say(
        "setup "
        + json.dumps(
            {
                "step0": step0,
                "step": step,
                "hess_norm": hess_norm,
                "bond": length,
                "kb": KB,
                "amplitude": amp_info["amplitude"],
                "b_min": b_min,
                "rmsd": perm_rmsd,
            }
        )
    )

    # A Matsubara mode with nu^2 above ||H|| / eta cannot move ln kappa by eta.
    nu_cut = float(np.sqrt(hess_norm / ETA))
    k_cap = int(np.ceil(nu_cut * beta / (2.0 * np.pi)))
    t_direct = time.perf_counter()
    saved, direct_stages, direct_calls = search_direct(
        pes.raw, seed.copy(), beta, masses, step, ETA, b_min, k_cap
    )
    direct_seconds = time.perf_counter() - t_direct
    say(
        "direct_search "
        + json.dumps({"seconds": direct_seconds, "calls": direct_calls})
    )
    with open(os.path.join(os.path.dirname(LOG), "paths.json"), "w") as handle:
        json.dump({f"k{int(k)}": saved[k].tolist() for k in saved}, handle)
        handle.write("\n")

    t_kappa = time.perf_counter()
    certificate = certify_rate(
        pes.raw, saved, beta, masses, x_ts, e_ts, h_s, step, ETA, b_min, k_cap
    )
    kappa_seconds = time.perf_counter() - t_kappa
    say(
        "certificate "
        + json.dumps(
            {
                key: certificate[key]
                for key in (
                    "kappa",
                    "rel",
                    "ln_sum",
                    "modes",
                    "nq",
                    "hill_tail",
                    "grid_dln",
                    "grid_tail",
                    "grid_nq",
                    "path_K",
                    "path_tail",
                    "half_width",
                    "bar",
                    "pass",
                    "xtb_gradients",
                    "cache_hits",
                )
            }
        )
    )

    # Benchmark the four Gram strategies on the K=14 orbit, gradients only.
    coeff14 = saved[14]
    nodes = nodes_of(coeff14, beta)
    energy, grad, _ = pes.raw(nodes, 1)
    probe = Orbit8(x_ts, e_ts, g_s, h_s, cperm)
    probe.assimilate(nodes, energy, grad, step)
    probe.fit(warm=None)
    gate = force_gate(weights_of(coeff14, beta), ETA)
    measured = benchmark(probe, masses, gate)
    say("benchmark " + json.dumps(measured))
    # Exact reuse is inside the gate. An approximation is eligible only if its
    # force error is inside the same gate. Kronecker does not carry a force
    # prediction here; its Gram error is reported and not used for the ladder.
    eligible = [("incremental", 0.0, measured["resolve_seconds"])]
    if measured["local_inside_gate"]:
        eligible.append(
            ("local", measured["local_force_error"], measured["local_seconds"])
        )
    if measured["inducing_inside_gate"]:
        eligible.append(
            (
                "inducing",
                measured["inducing_force_error"],
                measured["inducing_fit_seconds"],
            )
        )
    winner = min(eligible, key=lambda row: row[2])
    say(
        "winner "
        + json.dumps({"name": winner[0], "eligible": [row[0] for row in eligible]})
    )

    t_gp = time.perf_counter()
    orbit = Orbit8(x_ts, e_ts, g_s, h_s, cperm)
    gp_coeff, gp_stages, gp_calls = gp_rungs(
        pes.raw, orbit, seed.copy(), beta, masses, step, ETA, b_min, max(saved)
    )
    gp_seconds = time.perf_counter() - t_gp
    gp_rate = _eval_rate(
        pes.raw,
        gp_coeff,
        beta,
        masses,
        x_ts,
        e_ts,
        h_s,
        step,
        certificate["nq"],
        certificate["modes"],
    )
    _, b_gp = kinetic_integrals(gp_coeff, beta, masses)
    _, b_direct = kinetic_integrals(saved[max(saved)], beta, masses)
    say(
        "gp_rate "
        + json.dumps(
            {
                "kappa": gp_rate["kappa"],
                "ln": gp_rate["ln"],
                "dln": abs(gp_rate["ln"] - certificate["ln"]),
                "b_gp": float(b_gp),
                "b_direct": float(b_direct),
                "b_rel": abs(float(b_gp) - float(b_direct)) / abs(float(b_direct)),
            }
        )
    )
    summary = {
        "self_check": checked,
        "benchmark": measured,
        "winner": winner[0],
        "direct_stages": direct_stages,
        "direct_seconds": direct_seconds,
        "direct_calls": direct_calls,
        "certificate": {
            key: certificate[key]
            for key in certificate
            if key not in ("hill_rows", "path_rows")
        },
        "hill_rows": certificate["hill_rows"],
        "path_rows": certificate["path_rows"],
        "kappa_seconds": kappa_seconds,
        "gp_stages": gp_stages,
        "gp_seconds": gp_seconds,
        "gp_calls": gp_calls,
        "gp_refactors": orbit.n_refactor,
        "gp_resolves": orbit.n_resolve,
        "hardware": hardware(),
        "wall_seconds": direct_seconds + kappa_seconds + gp_seconds,
    }
    open(os.path.join(os.path.dirname(LOG), "summary.json"), "w").write(
        json.dumps(summary)
    )
    say(
        "FINAL "
        + json.dumps(
            {
                "winner": winner[0],
                "direct_s": direct_seconds,
                "gp_s": gp_seconds,
                "kappa": certificate["kappa"],
                "rel": certificate["rel"],
                "modes": certificate["modes"],
                "path_K": certificate["path_K"],
                "ln_sum": certificate["ln_sum"],
            }
        )
    )


if __name__ == "__main__":
    main()
