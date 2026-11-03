#!/usr/bin/env python3
"""Run 5: model changes on one fixed malonaldehyde orbit.

Every row is the relative Frobenius error of a predicted Cartesian Hessian
on the 129 unique beads of the uncoupled K=14 Hill grid. The analytic
posterior Hessian in ``manifold_ef`` is not modified. Hyperparameters are
chosen by the marginal likelihood, or by the condition-number floor, and
are not tuned on this error.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from itertools import permutations
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "gpr_optim" / "instanton" / "spectral"))

from gpr_optim.instanton.gate import Gate  # noqa: E402
from gpr_optim.instanton.gfn2 import GFN2  # noqa: E402
from gpr_optim.instanton.manifold_ef import ManifoldEnergyForce, _joint_unit  # noqa: E402
from gpr_optim.instanton.solve import TruePotential, kappa_from_w  # noqa: E402
from cc_galerkin import dealias_M, newton_cc  # noqa: E402
from spectral import (  # noqa: E402
    CallCounter,
    _unique_fold,
    fluctuation_samples,
    imaginary_mode,
    initial_coefficients,
    kinetic_integrals,
)

KB = 3.1668152e-6
# Acceptance tolerance on the instanton rate. A condition number kappa loses
# about log10(kappa) digits (Trefethen and Bau, Numerical Linear Algebra,
# Lecture 12). Float64 unit roundoff is 2^{-52}, so requiring kappa * u <= ETA
# leaves a relative accuracy ETA in the solved weights. The posterior Hessian
# is linear in those weights.
ETA = 1e-6
ROUND_OFF = float(np.finfo(np.float64).eps)
KAPPA_CEILING = ETA / ROUND_OFF
HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "data")
CACHE = os.path.join(tempfile.gettempdir(), "run5_oracle.npz")
OUT_JSON = os.path.join(tempfile.gettempdir(), "run5.json")


def rel_frob(hm, ht):
    rel = []
    for i in range(hm.shape[0]):
        den = np.linalg.norm(ht[i])
        rel.append(float(np.linalg.norm(hm[i] - ht[i]) / max(den, 1e-30)))
    rel = np.asarray(rel)
    order = np.argsort(rel)
    return {
        "median": float(np.median(rel)),
        "max": float(np.max(rel)),
        "mean": float(np.mean(rel)),
        "worst_index": int(order[-1]),
    }


def condition_number(matrix):
    """2-norm condition number. Exact eigenvalues, the matrix is symmetric."""
    sym = 0.5 * (matrix + matrix.T)
    ev = np.linalg.eigvalsh(sym)
    return float(ev[-1] / max(ev[0], 1e-300)), float(ev[0]), float(ev[-1])


def load_problem():
    meta = json.loads(open(os.path.join(DATA, "malo.json")).read())
    pes = GFN2(meta["symbols"], uhf=0, step=1e-4)
    x_ts = np.loadtxt(os.path.join(DATA, "malo_saddle_x.txt"))
    e_ts = float(np.loadtxt(os.path.join(DATA, "malo_saddle_e.txt")))
    h_ts = np.loadtxt(os.path.join(DATA, "malo_saddle_h.txt"))
    return meta, pes, x_ts, e_ts, h_ts


def build_oracle(pes, x_ts, e_ts, h_ts):
    if os.path.exists(CACHE):
        return np.load(CACHE)
    masses = pes.masses
    beta = 1.0 / (KB * 100.0)
    mode, _ = imaginary_mode(h_ts, masses)
    coeff = initial_coefficients(x_ts, mode, masses, beta, 0.6, 8)
    bare = TruePotential(pes.raw, step=1e-4)
    for k, tol, iters, cap in ((8, 1e-6, 8, 0.25), (14, 1e-7, 6, 0.15)):
        grown = np.zeros((k, coeff.shape[1]))
        grown[: coeff.shape[0]] = coeff
        coeff, _ = newton_cc(
            grown, beta, masses, bare.pes, CallCounter(), tol, iters, cap, dealias_M(k)
        )
    w, frames = fluctuation_samples(coeff, beta, masses, bare.pes, CallCounter(), 256)
    uniq, _, _ = _unique_fold(frames)
    energy_u, _, _ = pes.raw(uniq, 0)
    _, g, _ = pes.raw(uniq, 1)
    energy_full, _, _ = pes.raw(frames, 0)
    kappa, logk, action, raw = kappa_from_w(
        coeff, beta, masses, w, frames, energy_full, x_ts, e_ts, h_ts
    )
    n, d = uniq.shape
    eye = np.eye(d)
    step = 1e-4
    acc = np.zeros((n, d, d))
    for a in range(d):
        _, gp, _ = pes.raw(uniq + step * eye[a], 1)
        _, gm, _ = pes.raw(uniq - step * eye[a], 1)
        acc[:, a, :] = (gp - gm) / (2.0 * step)
    acc = 0.5 * (acc + np.transpose(acc, (0, 2, 1)))
    np.savez(
        CACHE,
        coeff=coeff,
        uniq=uniq,
        H=acc,
        energy=energy_u,
        grad=g,
        kappa=kappa,
        log_kappa=logk,
        action=action,
        raw=raw,
        beta=beta,
    )
    return np.load(CACHE)


def length_grid_of(z, count=8):
    spread = float(np.sqrt(np.mean(np.sum(np.asarray(z) ** 2, axis=1))))
    spread = max(spread, 1e-2)
    return np.geomspace(max(0.15, 0.2 * spread), max(8.0, 4.0 * spread), int(count))


def _joint_unit_fast(w):
    """Same blocks as ``_joint_unit``, scattered without a Python loop over entries."""
    nt, d = w.shape
    delta = w[:, None, :] - w[None, :, :]
    kern = np.exp(-0.5 * np.sum(delta * delta, axis=-1))
    eye = np.eye(d)
    gram = kern[:, :, None, None] * (
        eye[None, None, :, :] - delta[:, :, :, None] * delta[:, :, None, :]
    )
    blocks = np.zeros((nt, 1 + d, nt, 1 + d))
    blocks[:, 0, :, 0] = kern
    eg = kern[:, :, None] * delta
    blocks[:, 0, :, 1:] = eg
    blocks[:, 1:, :, 0] = -np.transpose(eg, (0, 2, 1))
    blocks[:, 1:, :, 1:] = np.transpose(gram, (0, 2, 1, 3))
    n = nt * (1 + d)
    return blocks.reshape(n, n)


def factor_block(z, energy, gradient, ell, j_e, j_g, log_jacobian=None):
    """Unit-magnitude joint factor with separate energy and gradient nuggets.

    Observations are residual energy and residual mass-weighted gradient.
    The packed target uses g_w = ell g_z, matching ``ManifoldEnergyForce``.
    """
    ell = float(ell)
    z = np.asarray(z, dtype=np.float64)
    energy = np.asarray(energy, dtype=np.float64)
    gradient = np.asarray(gradient, dtype=np.float64)
    w = z / ell
    y = np.concatenate([energy[:, None], gradient * ell], axis=1).reshape(-1)
    k1 = _joint_unit_fast(w)
    n, d = w.shape
    for t in range(n):
        base = t * (1 + d)
        k1[base, base] += float(j_e)
        grad_idx = np.arange(base + 1, base + 1 + d)
        k1[grad_idx, grad_idx] += float(j_g)
    chol, lower = cho_factor(k1, lower=True, check_finite=False)
    alpha = cho_solve((chol, lower), y, check_finite=False)
    quad = float(y @ alpha)
    nobs = y.size
    sigma2 = quad / nobs
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
    # Jacobian of g_w = ell g_z. An ARD model passes the sum of log ell_i.
    jac = n * d * np.log(ell) if log_jacobian is None else float(log_jacobian)
    marg = float(
        -0.5 * nobs * np.log(2.0 * np.pi)
        - 0.5 * nobs * np.log(sigma2)
        - 0.5 * logdet
        - 0.5 * nobs
        + jac
    )
    return {
        "marginal": marg,
        "sigma2": float(sigma2),
        "alpha": alpha,
        "chol": chol,
        "lower": lower,
        "w": w,
        "k1": k1,
        "ell": ell,
        "j_e": float(j_e),
        "j_g": float(j_g),
    }


def install_factor(gate, packed):
    model = gate.model
    model.length_scale = packed["ell"]
    model.sigma2 = packed["sigma2"]
    model.jitter = packed["j_g"]
    model.log_marginal = packed["marginal"]
    model._alpha = packed["alpha"]
    model._w = packed["w"]
    model._chol = packed["chol"]
    model._lower = packed["lower"]
    model._ready = True
    model._factor_n = model.n
    model._factor_ell = model.length_scale
    return gate


def gate_on_rows(x_ts, e_ts, h_ts, masses, sites, energy, grad, budget=10000):
    gate = Gate(
        lambda x, deriv: (_unused_raw(x, deriv)),
        x_ts,
        e_ts,
        np.zeros(x_ts.size),
        h_ts,
        masses,
        tau=1e-5,
        hess_step=1e-4,
        budget=budget,
    )
    gate._append(sites, energy, grad)
    return gate


def _unused_raw(x, deriv):
    raise RuntimeError("cached rows must not call the potential")


def noise_report(packed):
    ell = packed["ell"]
    sigma2 = packed["sigma2"]
    return {
        "length_scale": float(ell),
        "sigma2": float(sigma2),
        "jitter_energy": float(packed["j_e"]),
        "jitter_gradient": float(packed["j_g"]),
        "noise_energy": float(packed["j_e"] * sigma2),
        "noise_gradient_z": float(packed["j_g"] * sigma2 / ell**2),
        "log_marginal": float(packed["marginal"]),
    }


def predict_gate(gate, sites):
    return gate.mean_pes(sites, 2)[2]


def distance_scales(points):
    """Median nearest-neighbour distance and maximum separation.

    Both are distances in the coordinate the kernel sees. A length outside
    this interval is shorter than the data spacing or longer than the cloud.
    """
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]
    if n < 2:
        scale = max(float(np.linalg.norm(points)), ROUND_OFF)
        return scale, scale * np.exp(np.sqrt(ROUND_OFF))
    diff = points[:, None, :] - points[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    iu = np.triu_indices(n, 1)
    pair = dist[iu]
    np.fill_diagonal(dist, np.inf)
    nearest = np.min(dist, axis=1)
    lo = max(float(np.median(nearest)), ROUND_OFF * max(float(np.max(pair)), ROUND_OFF))
    hi = float(np.max(pair))
    if not hi > lo:
        hi = lo * np.exp(np.sqrt(ROUND_OFF))
    return lo, hi


def _lbfgs(objective, starts, bounds, maxiter):
    best = None
    for start in starts:
        res = minimize(
            objective,
            np.asarray(start, dtype=np.float64),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": int(maxiter), "ftol": float(np.sqrt(ROUND_OFF))},
        )
        if best is None or float(res.fun) < float(best.fun):
            best = res
    return best


def cond_from_chol(chol, n_iter=30):
    """2-norm condition estimate from a Cholesky factor, by power iteration."""
    n = chol.shape[0]
    v = np.ones(n) / np.sqrt(n)
    for _ in range(n_iter):
        w = chol @ (chol.T @ v)
        nrm = np.linalg.norm(w)
        if nrm == 0.0:
            break
        v = w / nrm
    hi = float(v @ (chol @ (chol.T @ v)))
    v = np.ones(n) / np.sqrt(n)
    for _ in range(n_iter):
        w = cho_solve((chol, True), v, check_finite=False)
        nrm = np.linalg.norm(w)
        if nrm == 0.0:
            break
        v = w / nrm
    lam_min = 1.0 / max(
        float(v @ cho_solve((chol, True), v, check_finite=False)), ROUND_OFF
    )
    return hi / max(lam_min, ROUND_OFF)


def project_factor(z, energy, grad, ell, j_e, j_g, log_jacobian=None):
    """Factor at these nuggets, raising both until the condition estimate is legal.

    The marginal likelihood is only a binary64 number while kappa_2 <= eta/u.
    Raising the nuggets by kappa/kappa_ceiling is the shift that puts a
    common diagonal on that ceiling. Four corrections cover a failed factor.
    """
    j_e = float(max(j_e, ROUND_OFF))
    j_g = float(max(j_g, ROUND_OFF))
    packed = None
    for _ in range(4):
        try:
            packed = factor_block(
                z, energy, grad, ell, j_e, j_g, log_jacobian=log_jacobian
            )
        except np.linalg.LinAlgError:
            j_e = min(j_e * KAPPA_CEILING, 1.0 / ROUND_OFF)
            j_g = min(j_g * KAPPA_CEILING, 1.0 / ROUND_OFF)
            continue
        cond = cond_from_chol(packed["chol"])
        packed = dict(packed)
        packed["j_e"] = j_e
        packed["j_g"] = j_g
        packed["cond_est"] = float(cond)
        if cond <= KAPPA_CEILING:
            return packed
        scale = cond / KAPPA_CEILING
        j_e = min(j_e * scale, 1.0 / ROUND_OFF)
        j_g = min(j_g * scale, 1.0 / ROUND_OFF)
    if packed is None:
        raise np.linalg.LinAlgError("no feasible nugget")
    return packed


def maximize_block(z, energy, grad, maxiter=40):
    """MAP of log length and two log nuggets under a flat Jeffreys prior.

    sigma^2 is profiled. Trial nuggets below the condition ceiling are raised
    onto it, so the maximizer never uses a Gram whose solve has lost the
    digits required of the Hessian. Three starts: the ends of the data-distance
    bracket and its log midpoint.
    """
    lo, hi = distance_scales(z)
    log_j_lo, log_j_hi = np.log(ROUND_OFF), -np.log(ROUND_OFF)
    bounds = [(np.log(lo), np.log(hi)), (log_j_lo, log_j_hi), (log_j_lo, log_j_hi)]
    mids = np.linspace(np.log(lo), np.log(hi), 3)

    def objective(theta):
        try:
            packed = project_factor(
                z,
                energy,
                grad,
                float(np.exp(theta[0])),
                float(np.exp(theta[1])),
                float(np.exp(theta[2])),
            )
        except np.linalg.LinAlgError:
            return 1e300
        return -packed["marginal"]

    res = _lbfgs(
        objective, [np.array([m, log_j_lo, log_j_lo]) for m in mids], bounds, maxiter
    )
    theta = np.asarray(res.x, dtype=np.float64)
    packed = project_factor(
        z,
        energy,
        grad,
        float(np.exp(theta[0])),
        float(np.exp(theta[1])),
        float(np.exp(theta[2])),
    )
    # One exact condition number at the reported point. If the estimate was low,
    # raise the nuggets once more from the eigenvalues.
    cond, _emin, _emax = condition_number(packed["k1"])
    if cond > KAPPA_CEILING:
        scale = cond / KAPPA_CEILING
        packed = project_factor(
            z, energy, grad, packed["ell"], packed["j_e"] * scale, packed["j_g"] * scale
        )
        cond = condition_number(packed["k1"])[0]
    info = {
        "length_lower": lo,
        "length_upper": hi,
        "length_on_bound": bool(
            min(abs(theta[0] - np.log(lo)), abs(theta[0] - np.log(hi)))
            <= np.sqrt(ROUND_OFF)
        ),
        "nfev": int(res.nfev),
        "success": bool(res.success),
        "maxiter": int(maxiter),
        "prior": "jeffreys_log",
        "cond_exact": float(cond),
    }
    return packed, info


def minimum_common_jitter(eigenvalues):
    """Smallest j with kappa_2(K0 + j I) <= KAPPA_CEILING.

    Eigenvalues of a common diagonal shift are lambda + j. j is at least one
    unit roundoff, because a smaller diagonal is not a representable relative
    perturbation of a unit kernel entry.
    """
    lam_min = max(float(eigenvalues[0]), 0.0)
    lam_max = float(eigenvalues[-1])
    j = (lam_max - KAPPA_CEILING * lam_min) / (KAPPA_CEILING - 1.0)
    return float(max(j, ROUND_OFF))


def maximize_length_at_floor(z, energy, grad):
    """Maximise the marginal likelihood over length, with the noise on the ceiling.

    At each length the common nugget is the smallest shift that puts the
    2-norm condition number on KAPPA_CEILING. That is a numerical constraint,
    not a prior.
    """
    lo, hi = distance_scales(z)

    def at(log_ell):
        ell = float(np.exp(log_ell))
        bare = _joint_unit_fast(z / ell)
        ev = np.linalg.eigvalsh(0.5 * (bare + bare.T))
        j = minimum_common_jitter(ev)
        return factor_block(z, energy, grad, ell, j, j)

    res = minimize_scalar(
        lambda t: -at(t)["marginal"],
        bounds=(np.log(lo), np.log(hi)),
        method="bounded",
        options={"xatol": float(np.sqrt(ROUND_OFF))},
    )
    packed = at(float(res.x))
    info = {
        "length_lower": lo,
        "length_upper": hi,
        "nfev": int(res.nfev),
        "success": bool(res.success),
        "kappa_ceiling": KAPPA_CEILING,
        "length_on_bound": bool(
            min(abs(float(res.x) - np.log(lo)), abs(float(res.x) - np.log(hi)))
            <= np.sqrt(ROUND_OFF)
        ),
    }
    return packed, info


def row_from_packed(packed, pred, H, force_calls, extra=None):
    info = noise_report(packed)
    cond, lo, hi = condition_number(packed["k1"])
    info.update(
        {
            "cond": cond,
            "eigenvalue_min": lo,
            "eigenvalue_max": hi,
            "error": rel_frob(pred, H),
            "force_calls": int(force_calls),
            "n": int(packed["w"].shape[0]),
            "flagged": False,
        }
    )
    if extra:
        info.update(extra)
    return info


def historical_library(x_ts, e_ts, h_ts, masses, sites, energy, grad, query, H):
    """The library fit, kept so the 33-versus-129 clue is the same measurement.

    Its relative nugget and its length grid are the library defaults. They are
    not derived in this run and the row is flagged.
    """
    gate = gate_on_rows(x_ts, e_ts, h_ts, masses, sites, energy, grad)
    gate._fit(force_length=True)
    pred = predict_gate(gate, query)
    packed = factor_block(
        gate.model.z,
        gate.model.energy,
        gate.model.gradient,
        gate.model.length_scale,
        gate.model.jitter,
        gate.model.jitter,
    )
    info = row_from_packed(packed, pred, H, sites.shape[0])
    info["flagged"] = True
    info["flag_reason"] = (
        "library default nugget 1e-10 and length grid factors 0.2 and 4"
    )
    info["library_length"] = float(gate.model.length_scale)
    info["library_sigma2"] = float(gate.model.sigma2)
    return info


def ard_lengths(z, energy, grad, j_e, j_g, ell_start):
    """One length per atom. Directions of one nucleus share a length.

    In mass-weighted coordinates the three axes of an atom are equivalent
    under rotation, so a length per Cartesian direction would pick the lab frame.
    Each atom is maximised by Brent, and sweeps stop when a pass raises the
    log marginal by less than 1. Kass and Raftery (1995) call 2 log B < 2
    not worth more than a bare mention. A safety cap of one sweep per atom
    is recorded if it binds.
    """
    n_atom = z.shape[1] // 3
    lo, hi = distance_scales(z)
    scales = np.full(n_atom, float(np.clip(ell_start, lo, hi)))

    def packed_of(trial):
        ell_c = np.repeat(trial, 3)
        log_jac = z.shape[0] * float(np.sum(np.log(ell_c)))
        return project_factor(
            z / ell_c, energy, grad * ell_c, 1.0, j_e, j_g, log_jacobian=log_jac
        )

    gains = []
    stopped = False
    for _sweep in range(n_atom):
        start = packed_of(scales)["marginal"]
        for atom in range(n_atom):

            def objective(log_s, atom=atom):
                trial = scales.copy()
                trial[atom] = float(np.exp(log_s))
                try:
                    return -packed_of(trial)["marginal"]
                except np.linalg.LinAlgError:
                    return 1e300

            res = minimize_scalar(
                objective,
                bounds=(np.log(lo), np.log(hi)),
                method="bounded",
                options={"xatol": float(np.sqrt(ROUND_OFF))},
            )
            scales[atom] = float(np.exp(res.x))
        gain = packed_of(scales)["marginal"] - start
        gains.append(float(gain))
        if gain < 1.0:
            stopped = True
            break
    packed = packed_of(scales)
    return scales, packed, gains, stopped, (lo, hi)


def install_ard(gate, scales, j_e, j_g):
    """Posterior in per-atom scaled coordinates. Stored rows stay unscaled."""
    z0 = np.array(gate.model.z, copy=True)
    e0 = np.array(gate.model.energy, copy=True)
    g0 = np.array(gate.model.gradient, copy=True)
    ell_c = np.repeat(np.asarray(scales, dtype=np.float64), 3)
    log_jac = z0.shape[0] * float(np.sum(np.log(ell_c)))
    packed = project_factor(
        z0 / ell_c, e0, g0 * ell_c, 1.0, j_e, j_g, log_jacobian=log_jac
    )
    model = ManifoldEnergyForce(z0.shape[1], length_scale=1.0, jitter=float(j_g))
    model.z = z0 / ell_c
    model.energy = e0
    model.gradient = g0 * ell_c
    model.length_scale = 1.0
    model.sigma2 = packed["sigma2"]
    model.log_marginal = packed["marginal"]
    model._alpha = packed["alpha"]
    model._w = packed["w"]
    model._chol = packed["chol"]
    model._lower = packed["lower"]
    model._ready = True
    model._factor_n = z0.shape[0]
    model._factor_ell = 1.0

    def mean_pes(x, deriv, model=model, ell_c=ell_c):
        z_phys = gate.to_z(x)
        mean, grad_w, hess_w, _std = model.posterior(
            z_phys / ell_c, hessian=deriv >= 2, variance=False
        )
        grad_z = grad_w / ell_c
        eq, gq = gate._quadratic(z_phys)
        energy = eq + mean
        grad = (gq + grad_z) * gate.sqrt_m
        if deriv < 1:
            return energy, None, None
        if deriv < 2:
            return energy, grad, None
        hess_z = hess_w / (ell_c[:, None] * ell_c[None, :])
        hz = gate.h_z + hess_z
        hess = hz * (gate.sqrt_m[:, None] * gate.sqrt_m[None, :])
        return energy, grad, hess

    gate.mean_pes = mean_pes
    return packed


def orbit_arc(z):
    step = np.linalg.norm(np.diff(z, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(step)])


def segment_cuts(cum, ell):
    """Cuts spaced by one correlation length. A segment needs two beads."""
    n = len(cum)
    cuts = [0]
    nxt = float(cum[0] + ell)
    for i in range(1, n - 1):
        if cum[i] >= nxt and i - cuts[-1] >= 2:
            cuts.append(i)
            nxt = float(cum[i] + ell)
    if n - cuts[-1] < 2 and len(cuts) > 1:
        cuts.pop()
    cuts.append(n)
    return cuts


def predict_rows(x_ts, e_ts, h_ts, masses, sites, energy, grad, query):
    gate = gate_on_rows(x_ts, e_ts, h_ts, masses, sites, energy, grad)
    packed, info = maximize_block(gate.model.z, gate.model.energy, gate.model.gradient)
    install_factor(gate, packed)
    return gate, packed, info, predict_gate(gate, query)


def hessian_from_scaled(model, ratio, query, x_ts, h_ts, masses):
    sm = np.sqrt(masses)
    z = (query - x_ts) * sm * ratio
    _mean, _grad, hess_z, _std = model.posterior(z, hessian=True, variance=False)
    hess_z = hess_z * ratio[None, :, None] * ratio[None, None, :]
    hz = h_ts / (sm[:, None] * sm[None, :])
    hz = 0.5 * (hz + hz.T)
    return (hz + hess_z) * (sm[:, None] * sm[None, :])


def quadratic_cart(x, x_ts, e_ts, h_ts, masses):
    x = np.asarray(x, dtype=np.float64).reshape(-1, x_ts.size)
    sm = np.sqrt(masses)
    z = (x - x_ts) * sm
    hz = h_ts / (sm[:, None] * sm[None, :])
    hz = 0.5 * (hz + hz.T)
    energy = e_ts + 0.5 * np.einsum("qi,ij,qj->q", z, hz, z)
    grad = (z @ hz) * sm
    hess = hz * (sm[:, None] * sm[None, :])
    return energy, grad, hess


def inverse_distance(x):
    """φ = 1/r for every atom pair. x is (n, 3 natom)."""
    n, d = x.shape
    nat = d // 3
    pos = x.reshape(n, nat, 3)
    cols = []
    pairs = []
    for i in range(nat):
        for j in range(i + 1, nat):
            dr = pos[:, i, :] - pos[:, j, :]
            r = np.linalg.norm(dr, axis=1)
            cols.append(1.0 / r)
            pairs.append((i, j))
    return np.column_stack(cols), pairs


def feature_jacobian(x, pairs):
    """dφ/dx with shape (n, nphi, d). d(1/r)/dx_i = -(x_i-x_j)/r^3."""
    n, d = x.shape
    nat = d // 3
    pos = x.reshape(n, nat, 3)
    jac = np.zeros((n, len(pairs), d))
    for p, (i, j) in enumerate(pairs):
        dr = pos[:, i, :] - pos[:, j, :]
        inv_r3 = np.sum(dr * dr, axis=1) ** -1.5
        jac[:, p, 3 * i : 3 * i + 3] = -dr * inv_r3[:, None]
        jac[:, p, 3 * j : 3 * j + 3] = dr * inv_r3[:, None]
    return jac


def kernel_blocks(phi_a, jac_a, phi_b, jac_b, ell):
    """Sexpat blocks. k = exp(-||φ_a-φ_b||^2 / ℓ^2), magnitude profiled out.

    Mixed Cartesian derivatives follow the pair contraction checked in
    ``tests/symbolic/test_sexpat_joint_covariance.py``. Feature Hessians do
    not enter ∂²k/∂x∂y.
    """
    u = phi_a[:, None, :] - phi_b[None, :, :]
    inv = 1.0 / float(ell) ** 2
    metric = inv * np.sum(u * u, axis=-1)
    k = np.exp(-np.minimum(metric, 80.0))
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


def assemble_joint(k, dk_a, dk_b, d2):
    n_a = k.shape[0]
    d = dk_a.shape[-1]
    blocks = np.empty((n_a, k.shape[1], 1 + d, 1 + d))
    blocks[:, :, 0, 0] = k
    blocks[:, :, 1:, 0] = dk_a
    blocks[:, :, 0, 1:] = dk_b
    blocks[:, :, 1:, 1:] = d2
    return blocks.transpose(0, 2, 1, 3).reshape(n_a * (1 + d), k.shape[1] * (1 + d))


def predict_from_features(phi_q, jac_q, phi_t, jac_t, alpha, ell):
    u = phi_q[:, None, :] - phi_t[None, :, :]
    inv = 1.0 / float(ell) ** 2
    k = np.exp(-np.minimum(inv * np.sum(u * u, axis=-1), 80.0))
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


class SexpatForceGP:
    """Squared exponential on inverse-distance features, Cartesian gradients.

    ``coord_perm`` symmetrizes the kernel as 1/2 (k(x,y) + k(Px, y)), where
    (Px)[i] = x[coord_perm[i]].
    """

    def __init__(self, jitter=1e-8, coord_perm=None):
        self.jitter = float(jitter)
        self.coord_perm = (
            None if coord_perm is None else np.asarray(coord_perm, dtype=int)
        )
        self.length_scale = None
        self.sigma2 = None
        self.cond = None
        self.log_marginal = None
        self.alpha = None
        self.x = None

    def fit(self, x, energy, grad, ell_grid):
        self.x = np.asarray(x, dtype=np.float64)
        energy = np.asarray(energy, dtype=np.float64)
        grad = np.asarray(grad, dtype=np.float64)
        y = np.concatenate([energy[:, None], grad], axis=1).reshape(-1)
        phi, pairs = inverse_distance(self.x)
        jac = feature_jacobian(self.x, pairs)
        self._phi = phi
        self._jac = jac
        self._pairs = pairs
        best = None
        for ell in np.asarray(ell_grid, dtype=np.float64):
            k1 = self._gram(phi, jac, float(ell))
            k1.flat[:: k1.shape[0] + 1] += self.jitter
            try:
                chol, lower = cho_factor(k1, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                continue
            alpha = cho_solve((chol, lower), y, check_finite=False)
            quad = float(y @ alpha)
            sigma2 = quad / y.size
            logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
            marg = float(
                -0.5 * y.size * np.log(2.0 * np.pi)
                - 0.5 * y.size * np.log(sigma2)
                - 0.5 * logdet
                - 0.5 * y.size
            )
            if best is None or marg > best[0]:
                best = (marg, float(ell), alpha, sigma2, k1, chol)
        if best is None:
            raise np.linalg.LinAlgError("Sexpat factor")
        self.log_marginal = best[0]
        self.length_scale = best[1]
        self.alpha = best[2]
        self.sigma2 = best[3]
        self._k1 = best[4]
        self.cond = condition_number(best[4])[0]
        return self

    def _factor_at(self, phi, jac, y, ell, jitter):
        k1 = self._gram(phi, jac, float(ell))
        k1.flat[:: k1.shape[0] + 1] += float(jitter)
        chol, lower = cho_factor(k1, lower=True, check_finite=False)
        alpha = cho_solve((chol, lower), y, check_finite=False)
        quad = float(y @ alpha)
        sigma2 = quad / y.size
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
        nobs = y.size
        marg = float(
            -0.5 * nobs * np.log(2.0 * np.pi)
            - 0.5 * nobs * np.log(sigma2)
            - 0.5 * logdet
            - 0.5 * nobs
        )
        return marg, float(ell), alpha, float(sigma2), k1, float(jitter)

    def fit_ml2(self, x, energy, grad):
        """Jeffreys prior on log length and log relative nugget. sigma^2 is profiled.

        The search interval for the length is the training set's own feature
        distances. The nugget lies between one unit roundoff and the reciprocal,
        the range in which it is distinguishable from a unit kernel diagonal.
        """
        self.x = np.asarray(x, dtype=np.float64)
        energy = np.asarray(energy, dtype=np.float64)
        grad = np.asarray(grad, dtype=np.float64)
        y = np.concatenate([energy[:, None], grad], axis=1).reshape(-1)
        phi, pairs = inverse_distance(self.x)
        jac = feature_jacobian(self.x, pairs)
        self._phi = phi
        self._jac = jac
        self._pairs = pairs
        lo, hi = distance_scales(phi)
        log_j_lo, log_j_hi = np.log(ROUND_OFF), -np.log(ROUND_OFF)
        bounds = [(np.log(lo), np.log(hi)), (log_j_lo, log_j_hi)]
        mids = np.linspace(np.log(lo), np.log(hi), 3)

        def factor_feasible(ell, jitter):
            jitter = float(max(jitter, ROUND_OFF))
            last = None
            for _ in range(4):
                try:
                    last = self._factor_at(phi, jac, y, ell, jitter)
                except np.linalg.LinAlgError:
                    jitter = min(jitter * KAPPA_CEILING, 1.0 / ROUND_OFF)
                    continue
                chol, _lower = cho_factor(last[4], lower=True, check_finite=False)
                cond = cond_from_chol(chol)
                if cond <= KAPPA_CEILING:
                    return last, jitter, cond
                jitter = min(jitter * cond / KAPPA_CEILING, 1.0 / ROUND_OFF)
            if last is None:
                raise np.linalg.LinAlgError("Sexpat nugget")
            return last, jitter, cond

        def objective(theta):
            try:
                got, _jitter, _cond = factor_feasible(
                    float(np.exp(theta[0])), float(np.exp(theta[1]))
                )
            except np.linalg.LinAlgError:
                return 1e300
            return -got[0]

        starts = [np.array([m, log_j_lo]) for m in mids]
        best = None
        nfev = 0
        for start in starts:
            res = minimize(
                objective,
                start,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 40, "ftol": np.sqrt(ROUND_OFF)},
            )
            nfev += int(res.nfev)
            if best is None or res.fun < best.fun:
                best = res
        got, jitter, _cond = factor_feasible(
            float(np.exp(best.x[0])), float(np.exp(best.x[1]))
        )
        marg, ell, alpha, sigma2, k1, _jit = got
        self.log_marginal = marg
        self.length_scale = ell
        self.alpha = alpha
        self.sigma2 = sigma2
        self.jitter = jitter
        self._k1 = k1
        self.cond = condition_number(k1)[0]
        self.nfev = nfev
        self.length_lower = lo
        self.length_upper = hi
        self.length_on_bound = bool(
            min(abs(best.x[0] - np.log(lo)), abs(best.x[0] - np.log(hi)))
            <= np.sqrt(ROUND_OFF)
        )
        return self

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

    def differentiation_step(self):
        """Central-difference step for the Cartesian Hessian of the posterior.

        Balance h^2/6 * (sigma/L^4) against roundoff u*(sigma/L)/h. The feature
        length converts to a Cartesian length by the largest singular value of
        dφ/dx, the local stretch of the inverse-distance chart.
        """
        largest = []
        for i in range(self._jac.shape[0]):
            largest.append(float(np.linalg.svd(self._jac[i], compute_uv=False)[0]))
        cartesian = self.length_scale / max(float(np.median(largest)), ROUND_OFF)
        return float(cartesian * (6.0 * ROUND_OFF) ** (1.0 / 3.0))

    def predict_hessian(self, x, step=None):
        x = np.asarray(x, dtype=np.float64)
        if step is None:
            step = self.differentiation_step()
        self.fd_step = float(step)
        n, d = x.shape
        # Three Cartesian directions per batch, plus the unshifted gradient.
        acc = np.zeros((n, d, d))
        for start in range(0, d, 3):
            cols = range(start, min(start + 3, d))
            pieces = [x]
            for i in cols:
                xp = np.array(x, copy=True)
                xm = np.array(x, copy=True)
                xp[:, i] += step
                xm[:, i] -= step
                pieces.append(xp)
                pieces.append(xm)
            _e, g = self.predict_energy_grad(np.vstack(pieces))
            g = g.reshape(len(pieces), n, d)
            for local, i in enumerate(cols):
                gp = g[1 + 2 * local]
                gm = g[2 + 2 * local]
                acc[:, :, i] = (gp - gm) / (2.0 * step)
        return 0.5 * (acc + np.transpose(acc, (0, 2, 1)))


def permute_geometry(x, atom_perm):
    pos = np.asarray(x, dtype=np.float64).reshape(x.shape[0], -1, 3)
    return pos[:, atom_perm, :].reshape(x.shape)


def find_mirror(a, b, symbols):
    """Best atom permutation taking b onto a, and the best involution."""
    groups = {}
    for i, symbol in enumerate(symbols):
        groups.setdefault(symbol, []).append(i)
    aa = a.reshape(-1, 3)
    aa_c = aa - aa.mean(0)
    best = None
    best_inv = None
    choices = [list(permutations(groups[s])) for s in ("O", "C", "H")]
    for po in choices[0]:
        for pc in choices[1]:
            for ph in choices[2]:
                perm = np.arange(len(symbols))
                for src, dst in zip(groups["O"], po):
                    perm[src] = dst
                for src, dst in zip(groups["C"], pc):
                    perm[src] = dst
                for src, dst in zip(groups["H"], ph):
                    perm[src] = dst
                moved = b.reshape(-1, 3)[perm]
                raw = float(np.linalg.norm(moved - aa))
                bb = moved - moved.mean(0)
                u, _s, vt = np.linalg.svd(bb.T @ aa_c)
                rot = vt.T @ u.T
                if np.linalg.det(rot) < 0:
                    vt = vt.copy()
                    vt[-1] *= -1
                    rot = vt.T @ u.T
                aligned = float(np.linalg.norm(bb @ rot - aa_c))
                row = {
                    "perm": perm.copy(),
                    "raw": raw,
                    "aligned": aligned,
                    "involution": bool(np.all(perm[perm] == np.arange(len(perm)))),
                }
                if best is None or aligned < best["aligned"]:
                    best = row
                if row["involution"] and (
                    best_inv is None or aligned < best_inv["aligned"]
                ):
                    best_inv = row
    return best, best_inv


def coord_perm_from_atoms(atom_perm):
    atom_perm = np.asarray(atom_perm, dtype=int)
    coord = np.empty(atom_perm.size * 3, dtype=int)
    for i, src in enumerate(atom_perm):
        coord[3 * i : 3 * i + 3] = 3 * src + np.arange(3)
    return coord


def sexpat_error(
    x_train, e_train, g_train, query, H, x_ts, e_ts, h_mean, masses, coord_perm
):
    eq, gq, _hq = quadratic_cart(x_train, x_ts, e_ts, h_mean, masses)
    model = SexpatForceGP(coord_perm=coord_perm)
    model.fit_ml2(x_train, e_train - eq, g_train - gq)
    h_res = model.predict_hessian(query)
    _eq, _gq, h_base = quadratic_cart(query, x_ts, e_ts, h_mean, masses)
    pred = h_res + h_base
    return {
        "length_scale": float(model.length_scale),
        "length_lower": float(model.length_lower),
        "length_upper": float(model.length_upper),
        "length_on_bound": bool(model.length_on_bound),
        "sigma2": float(model.sigma2),
        "jitter": float(model.jitter),
        "noise_energy": float(model.jitter * model.sigma2),
        "noise_gradient": float(model.jitter * model.sigma2),
        "log_marginal": float(model.log_marginal),
        "cond": float(model.cond),
        "fd_step": float(model.fd_step),
        "nfev": int(model.nfev),
        "error": rel_frob(pred, H),
        "force_calls": int(x_train.shape[0]),
        "n": int(x_train.shape[0]),
        "symmetrized": coord_perm is not None,
        "flagged": False,
        "prior": "jeffreys_log",
    }


def local_segments(x_ts, e_ts, h_ts, masses, uniq, energy, grad, H, x_ref):
    """Segments one correlation length long, each with its own ML-II fit."""
    sm = np.sqrt(masses)
    z = (uniq - x_ref) * sm
    # The correlation length is the ML-II length of the whole orbit.
    gate = gate_on_rows(x_ts, e_ts, h_ts, masses, uniq, energy, grad)
    packed, meta = maximize_block(gate.model.z, gate.model.energy, gate.model.gradient)
    ell = float(packed["ell"])
    cum = orbit_arc(z)
    cuts = segment_cuts(cum, ell)
    pred = np.zeros_like(H)
    scales = []
    for s in range(len(cuts) - 1):
        sel = np.arange(cuts[s], cuts[s + 1])
        _g, piece, info, block = predict_rows(
            x_ts, e_ts, h_ts, masses, uniq[sel], energy[sel], grad[sel], uniq[sel]
        )
        pred[sel] = block
        scales.append(
            {
                "segment": s,
                "n": int(sel.size),
                "arc_start": float(cum[sel[0]]),
                "arc_end": float(cum[sel[-1]]),
                "length_scale": float(piece["ell"]),
                "sigma2": float(piece["sigma2"]),
                "noise_energy": float(piece["j_e"] * piece["sigma2"]),
                "noise_gradient_z": float(
                    piece["j_g"] * piece["sigma2"] / piece["ell"] ** 2
                ),
                "success": info["success"],
            }
        )
    return {
        "correlation_length": ell,
        "arc_length": float(cum[-1]),
        "segments": scales,
        "error": rel_frob(pred, H),
        "force_calls": int(uniq.shape[0]),
        "flagged": False,
    }


def trust_region(x_ts, e_ts, h_ts, masses, uniq, energy, grad, H, x_ref):
    """Each bead is predicted from the orbit within one correlation length.

    The window is the global ML-II length. Inside it, length and both nuggets
    are re-maximised from that solution, with a short L-BFGS cap.
    """
    sm = np.sqrt(masses)
    z = (uniq - x_ref) * sm
    gate = gate_on_rows(x_ts, e_ts, h_ts, masses, uniq, energy, grad)
    packed, _meta = maximize_block(gate.model.z, gate.model.energy, gate.model.gradient)
    ell = float(packed["ell"])
    cum = orbit_arc(z)
    pred = np.zeros_like(H)
    lengths = []
    n = uniq.shape[0]
    for i in range(n):
        sel = np.where(np.abs(cum - cum[i]) <= ell)[0]
        sub = gate_on_rows(x_ts, e_ts, h_ts, masses, uniq[sel], energy[sel], grad[sel])
        # One start: the global solution, projected into this window's bracket.
        lo, hi = distance_scales(sub.model.z)
        theta0 = np.log(
            [
                float(np.clip(packed["ell"], lo, hi)),
                float(np.clip(packed["j_e"], ROUND_OFF, 1.0 / ROUND_OFF)),
                float(np.clip(packed["j_g"], ROUND_OFF, 1.0 / ROUND_OFF)),
            ]
        )
        log_j_lo, log_j_hi = np.log(ROUND_OFF), -np.log(ROUND_OFF)
        bounds = [(np.log(lo), np.log(hi)), (log_j_lo, log_j_hi), (log_j_lo, log_j_hi)]

        def objective(theta, z=sub.model.z, e=sub.model.energy, g=sub.model.gradient):
            try:
                got = factor_block(
                    z,
                    e,
                    g,
                    float(np.exp(theta[0])),
                    float(np.exp(theta[1])),
                    float(np.exp(theta[2])),
                )
            except np.linalg.LinAlgError:
                return 1e300
            return -got["marginal"]

        res = minimize(
            objective,
            theta0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 8, "ftol": float(np.sqrt(ROUND_OFF))},
        )
        got = factor_block(
            sub.model.z,
            sub.model.energy,
            sub.model.gradient,
            float(np.exp(res.x[0])),
            float(np.exp(res.x[1])),
            float(np.exp(res.x[2])),
        )
        install_factor(sub, got)
        pred[i : i + 1] = predict_gate(sub, uniq[i : i + 1])
        lengths.append(float(got["ell"]))
    return {
        "correlation_length": ell,
        "arc_length": float(cum[-1]),
        "length_scale_median": float(np.median(lengths)),
        "length_scale_min": float(np.min(lengths)),
        "length_scale_max": float(np.max(lengths)),
        "error": rel_frob(pred, H),
        "force_calls": int(n),
        "flagged": False,
        "optim_maxiter": 8,
    }


def gfn1_hessian(numbers, x_ts, step):
    """GFN1-xTB Hessian by the same central-difference rule as the GFN2 oracle."""
    import os
    from tblite.interface import Calculator

    d = x_ts.size
    eye = np.eye(d)

    def grad(point):
        saved = os.dup(1)
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1)
        try:
            calc = Calculator("GFN1-xTB", numbers, point.reshape(-1, 3))
            return np.asarray(
                calc.singlepoint().get("gradient"), dtype=np.float64
            ).reshape(-1)
        finally:
            os.dup2(saved, 1)
            os.close(saved)
            os.close(null)

    acc = np.zeros((d, d))
    for a in range(d):
        gp = grad(x_ts + step * eye[a])
        gm = grad(x_ts - step * eye[a])
        acc[a, :] = (gp - gm) / (2.0 * step)
    return 0.5 * (acc + acc.T)


def _self_test():
    """Kernel derivatives agree with finite differences, and the joint matrix is symmetric."""
    rng = np.random.default_rng(0)
    nat = 3
    d = 9
    x = rng.normal(scale=0.3, size=(5, nat, 3))
    x[:, 1, :] += np.array([1.7, 0.1, 0.0])
    x[:, 2, :] += np.array([-0.4, 1.6, 0.2])
    x = x.reshape(5, d)
    phi, pairs = inverse_distance(x)
    jac = feature_jacobian(x, pairs)
    ell = 0.4
    k, dk_a, dk_b, d2 = kernel_blocks(phi, jac, phi, jac, ell)
    gram = assemble_joint(k, dk_a, dk_b, d2)
    sym_err = float(np.max(np.abs(gram - gram.T)))
    # Finite difference of k and of ∂k/∂x_b against the assembled derivatives.
    step = 1e-6
    i, j = 0, 1
    base = x[i].copy()
    fd_a = np.zeros(d)
    for a in range(d):
        xp = base.copy()
        xm = base.copy()
        xp[a] += step
        xm[a] -= step
        kp, _pairs = inverse_distance(xp[None, :])
        km, _ = inverse_distance(xm[None, :])
        up = kp[0] - phi[j]
        um = km[0] - phi[j]
        inv = 1.0 / ell**2
        fp = np.exp(-inv * np.dot(up, up))
        fm = np.exp(-inv * np.dot(um, um))
        fd_a[a] = (fp - fm) / (2.0 * step)
    grad_err = float(np.max(np.abs(fd_a - dk_a[i, j])))
    # Train on random values and check that predict_grad matches a difference of predict_energy.
    # A draw from the kernel at a known length, so the weights stay moderate.
    k_draw, dk_a_draw, dk_b_draw, d2_draw = kernel_blocks(phi, jac, phi, jac, 0.4)
    k_draw = assemble_joint(k_draw, dk_a_draw, dk_b_draw, d2_draw)
    k_draw.flat[:: k_draw.shape[0] + 1] += 1e-6
    y_draw = k_draw @ rng.normal(size=k_draw.shape[0])
    y_e = y_draw.reshape(5, 1 + d)[:, 0]
    y_g = y_draw.reshape(5, 1 + d)[:, 1:]
    model = SexpatForceGP(jitter=1e-6)
    model.fit(x, y_e, y_g, np.array([0.2, 0.4, 0.8]))
    q = x[:2] + rng.normal(scale=0.02, size=(2, d))
    e_q, g_q = model.predict_energy_grad(q)
    fd = np.zeros_like(g_q)
    step = 1e-5
    for a in range(d):
        qp = q.copy()
        qm = q.copy()
        qp[:, a] += step
        qm[:, a] -= step
        ep, _ = model.predict_energy_grad(qp)
        em, _ = model.predict_energy_grad(qm)
        fd[:, a] = (ep - em) / (2.0 * step)
    pred_err = float(np.max(np.abs(fd - g_q)))
    # Interpolation of the training rows, up to the nugget.
    e_t, g_t = model.predict_energy_grad(x)
    interp = float(np.max(np.abs(e_t - y_e)) + np.max(np.abs(g_t - y_g)))
    # Symmetrized kernel, same two checks, on an involution that swaps atoms 0 and 1.
    atom = np.array([1, 0, 2])
    cperm = coord_perm_from_atoms(atom)
    sym = SexpatForceGP(jitter=1e-6, coord_perm=cperm)
    sym.fit(x, y_e, y_g, np.array([0.4]))
    gram_s = sym._k1
    sym_sym = float(np.max(np.abs(gram_s - gram_s.T)))
    e_s, g_s = sym.predict_energy_grad(q)
    fd_s = np.zeros_like(g_s)
    for a in range(d):
        qp = q.copy()
        qm = q.copy()
        qp[:, a] += step
        qm[:, a] -= step
        ep, _ = sym.predict_energy_grad(qp)
        em, _ = sym.predict_energy_grad(qm)
        fd_s[:, a] = (ep - em) / (2.0 * step)
    sym_pred = float(np.max(np.abs(fd_s - g_s)))
    # Block nugget matches the library marginal when both nuggets equal the library jitter.
    z = rng.normal(size=(4, d))
    er = rng.normal(size=4)
    gr = rng.normal(size=(4, d))
    lib = ManifoldEnergyForce(d, jitter=1e-8)
    lib.add(z, er, gr)
    lib.set_length_scale(1.3)
    packed = factor_block(z, er, gr, 1.3, 1e-8, 1e-8)
    marg_err = abs(packed["marginal"] - float(lib.log_marginal))
    report = {
        "gram_asymmetry": sym_err,
        "dk_fd": grad_err,
        "predict_grad_fd": pred_err,
        "interpolation": interp,
        "sym_gram_asymmetry": sym_sym,
        "sym_predict_grad_fd": sym_pred,
        "marginal_matches_library": marg_err,
    }
    if sym_err > 1e-8 or grad_err > 1e-6 or pred_err > 1e-5 or interp > 1e-4:
        raise AssertionError(report)
    if sym_sym > 1e-8 or sym_pred > 1e-5 or marg_err > 1e-5:
        raise AssertionError(report)
    # The fast joint matrix is the library matrix.
    w = rng.normal(size=(4, d))
    fast = _joint_unit_fast(w)
    slow = _joint_unit(w)
    report["joint_matches_library"] = float(np.max(np.abs(fast - slow)))
    if report["joint_matches_library"] > 1e-12:
        raise AssertionError(report)
    return report


def nodes_of(coeff, beta, quad_m):
    from cc_galerkin import cc_grid, cosine_at

    theta, _, _ = cc_grid(quad_m, beta)
    return cosine_at(coeff, theta)


def projected_residual(coeff, beta, masses, raw, quad_m):
    from gpr_optim.instanton.outer import _true_pes, projected_residual as _proj

    return _proj(coeff, beta, masses, _true_pes(raw), quad_m)


def run_coupled(kind, raw, x_ts, e_ts, h_ts, masses, beta, static):
    """Newton on the winning surrogate, scored by the true residual.

    K grows 8 then 14 from the same cosine seed as the uncoupled solve.
    Each outer pass refits on the true gradients of the current quadrature
    nodes. The collapse floor is 0, the same as the uncoupled Newton.
    """
    mode, _ = imaginary_mode(h_ts, masses)
    coeff = initial_coefficients(x_ts, mode, masses, beta, 0.6, 8)
    history = []
    calls = {"gradient": 0, "hessian": 0}
    h_mean = h_ts
    if kind in ("mean_gfn1", "residual_gfn1"):
        h_mean = static["gfn1_hessian"]
    sexpat_state = {
        "x": np.zeros((0, x_ts.size)),
        "e": np.zeros(0),
        "g": np.zeros((0, x_ts.size)),
    }
    gate = None
    if kind in ("ml2", "floor", "ard", "residual_gfn1"):
        gate = Gate(
            raw,
            x_ts,
            e_ts,
            np.zeros(x_ts.size),
            h_mean,
            masses,
            tau=1e-5,
            hess_step=1e-4,
            budget=512,
        )

    def surface(nodes):
        if kind in ("mean_saddle", "mean_gfn1"):

            def pes(x, deriv):
                e, g, h = quadratic_cart(x, x_ts, e_ts, h_mean, masses)
                if deriv < 1:
                    return e, None, None
                if deriv < 2:
                    return e, g, None
                return e, g, np.broadcast_to(h, (x.shape[0],) + h.shape).copy()

            return pes
        if kind in ("ml2", "floor", "residual_gfn1", "ard"):
            e, g, _ = raw(nodes, 1)
            calls["gradient"] += int(nodes.shape[0])
            gate._append(nodes, e, g)
            z, er, gr = gate.model.z, gate.model.energy, gate.model.gradient
            if kind == "floor":
                packed, _info = maximize_length_at_floor(z, er, gr)
                install_factor(gate, packed)
            elif kind == "ard":
                base, _info = maximize_block(z, er, gr, maxiter=20)
                scales, _packed, _gains, _stopped, _bounds = ard_lengths(
                    z, er, gr, base["j_e"], base["j_g"], base["ell"]
                )
                install_ard(gate, scales, base["j_e"], base["j_g"])
            else:
                packed, _info = maximize_block(z, er, gr, maxiter=20)
                install_factor(gate, packed)
            return gate.mean_pes
        if kind in ("sexpat", "sexpat_sym"):
            e, g, _ = raw(nodes, 1)
            calls["gradient"] += int(nodes.shape[0])
            eq, gq, _h = quadratic_cart(nodes, x_ts, e_ts, h_ts, masses)
            sexpat_state["x"] = (
                np.vstack([sexpat_state["x"], nodes])
                if sexpat_state["x"].size
                else nodes
            )
            sexpat_state["e"] = np.concatenate([sexpat_state["e"], e - eq])
            sexpat_state["g"] = (
                np.vstack([sexpat_state["g"], g - gq])
                if sexpat_state["g"].size
                else g - gq
            )
            # Drop near-duplicates so a rejected step does not singularize K.
            keep = _unique_rows(sexpat_state["x"])
            sexpat_state["x"] = sexpat_state["x"][keep]
            sexpat_state["e"] = sexpat_state["e"][keep]
            sexpat_state["g"] = sexpat_state["g"][keep]
            model = SexpatForceGP(
                coord_perm=static.get("coord_perm") if kind == "sexpat_sym" else None,
            )
            model.fit_ml2(sexpat_state["x"], sexpat_state["e"], sexpat_state["g"])

            def pes(x, deriv, model=model):
                er, gr = model.predict_energy_grad(x)
                eq, gq, hq = quadratic_cart(x, x_ts, e_ts, h_ts, masses)
                if deriv < 1:
                    return eq + er, None, None
                if deriv < 2:
                    return eq + er, gq + gr, None
                return eq + er, gq + gr, hq + model.predict_hessian(x)

            return pes
        if kind == "local":
            e, g, _ = raw(nodes, 1)
            calls["gradient"] += int(nodes.shape[0])
            whole = Gate(
                raw,
                x_ts,
                e_ts,
                np.zeros(x_ts.size),
                h_ts,
                masses,
                tau=1e-5,
                hess_step=1e-4,
                budget=512,
            )
            whole._append(nodes, e, g)
            base, _info = maximize_block(
                whole.model.z, whole.model.energy, whole.model.gradient, maxiter=15
            )
            cuts = segment_cuts(
                orbit_arc((nodes - x_ts) * np.sqrt(masses)), float(base["ell"])
            )
            gates = []
            for s in range(len(cuts) - 1):
                sel = np.arange(cuts[s], cuts[s + 1])
                piece = Gate(
                    raw,
                    x_ts,
                    e_ts,
                    np.zeros(x_ts.size),
                    h_ts,
                    masses,
                    tau=1e-5,
                    hess_step=1e-4,
                    budget=512,
                )
                piece._append(nodes[sel], e[sel], g[sel])
                got, _meta = maximize_block(
                    piece.model.z, piece.model.energy, piece.model.gradient, maxiter=15
                )
                install_factor(piece, got)
                gates.append((sel, piece))

            def pes(x, deriv, gates=gates):
                # Queries stay in quadrature order. A shorter line-search batch
                # uses the nearest training index.
                out_e = np.zeros(x.shape[0])
                out_g = np.zeros_like(x)
                out_h = np.zeros((x.shape[0], x.shape[1], x.shape[1]))
                for sel, piece in gates:
                    if x.shape[0] == nodes.shape[0]:
                        block = x[sel]
                        e, g, h = piece.mean_pes(block, deriv if deriv >= 1 else 0)
                        if deriv < 1:
                            out_e[sel] = e
                        elif deriv < 2:
                            out_e[sel] = e
                            out_g[sel] = g
                        else:
                            out_e[sel] = e
                            out_g[sel] = g
                            out_h[sel] = h
                if x.shape[0] != nodes.shape[0]:
                    return _nearest_segment_pes(x, nodes, gates, deriv, x_ts, masses)
                if deriv < 1:
                    return out_e, None, None
                if deriv < 2:
                    return out_e, out_g, None
                return out_e, out_g, out_h

            return pes
        if kind == "trust":
            e, g, _ = raw(nodes, 1)
            calls["gradient"] += int(nodes.shape[0])
            pieces = []
            whole = Gate(
                raw,
                x_ts,
                e_ts,
                np.zeros(x_ts.size),
                h_ts,
                masses,
                tau=1e-5,
                hess_step=1e-4,
                budget=512,
            )
            whole._append(nodes, e, g)
            base, _info = maximize_block(
                whole.model.z, whole.model.energy, whole.model.gradient, maxiter=15
            )
            cum = orbit_arc((nodes - x_ts) * np.sqrt(masses))
            n_nodes = nodes.shape[0]
            for i in range(n_nodes):
                sel = np.where(np.abs(cum - cum[i]) <= float(base["ell"]))[0]
                piece = Gate(
                    raw,
                    x_ts,
                    e_ts,
                    np.zeros(x_ts.size),
                    h_ts,
                    masses,
                    tau=1e-5,
                    hess_step=1e-4,
                    budget=512,
                )
                piece._append(nodes[sel], e[sel], g[sel])
                got, _meta = maximize_block(
                    piece.model.z, piece.model.energy, piece.model.gradient, maxiter=8
                )
                install_factor(piece, got)
                pieces.append(piece)

            def pes(x, deriv, pieces=pieces, nodes=nodes):
                if x.shape[0] != len(pieces):
                    zq = (x - x_ts) * np.sqrt(masses)
                    zt = (nodes - x_ts) * np.sqrt(masses)
                    nearest = np.argmin(
                        np.linalg.norm(zq[:, None, :] - zt[None, :, :], axis=-1), axis=1
                    )
                    out_e = np.zeros(x.shape[0])
                    out_g = np.zeros_like(x)
                    out_h = np.zeros((x.shape[0], x.shape[1], x.shape[1]))
                    for i, piece in enumerate(pieces):
                        idx = np.where(nearest == i)[0]
                        if idx.size == 0:
                            continue
                        ee, gg, hh = piece.mean_pes(x[idx], max(deriv, 0))
                        out_e[idx] = ee
                        if deriv >= 1:
                            out_g[idx] = gg
                        if deriv >= 2:
                            out_h[idx] = hh
                    if deriv < 1:
                        return out_e, None, None
                    if deriv < 2:
                        return out_e, out_g, None
                    return out_e, out_g, out_h
                out_e = np.zeros(x.shape[0])
                out_g = np.zeros_like(x)
                out_h = np.zeros((x.shape[0], x.shape[1], x.shape[1]))
                for i, piece in enumerate(pieces):
                    ee, gg, hh = piece.mean_pes(x[i : i + 1], max(deriv, 0))
                    out_e[i] = ee[0]
                    if deriv >= 1:
                        out_g[i] = gg[0]
                    if deriv >= 2:
                        out_h[i] = hh[0]
                if deriv < 1:
                    return out_e, None, None
                if deriv < 2:
                    return out_e, out_g, None
                return out_e, out_g, out_h

            return pes
        raise ValueError(kind)

    for k, tol, cap in ((8, 1e-6, 0.25), (14, 1e-7, 0.15)):
        grown = np.zeros((k, coeff.shape[1]))
        grown[: coeff.shape[0]] = coeff
        coeff = grown
        quad = dealias_M(k)
        _kin, b0 = kinetic_integrals(coeff, beta, masses)
        floor = 0.0
        for outer in range(6):
            nodes = nodes_of(coeff, beta, quad)
            pes = surface(nodes)
            coeff, hist = newton_cc(
                coeff, beta, masses, pes, CallCounter(), tol, 4, cap, quad, floor
            )
            true_res = projected_residual(coeff, beta, masses, raw, quad)
            calls["gradient"] += int(quad + 1)
            _kin, b_int = kinetic_integrals(coeff, beta, masses)
            rejected = any(row.get("line_search") == "rejected" for row in hist)
            history.append(
                {
                    "K": int(k),
                    "outer": int(outer),
                    "gp_residual": float(hist[-1]["residual"]),
                    "true_residual": float(true_res),
                    "b_int": float(b_int),
                    "b_floor": float(floor),
                    "rejected": bool(rejected),
                    "gradient_calls": int(calls["gradient"]),
                }
            )
            print("coupled", json.dumps(history[-1]), flush=True)
            if true_res < tol and not rejected and b_int >= floor:
                break
    final = history[-1]
    converged = bool(
        final["true_residual"] < 1e-7 and not final["rejected"] and final["b_int"] > 1.0
    )
    result = {
        "kind": kind,
        "history": history,
        "true_residual": final["true_residual"],
        "b_int": final["b_int"],
        "converged": converged,
        "gradient_calls": int(calls["gradient"]),
    }
    if converged:
        bare = TruePotential(raw, step=1e-4)
        w, frames = fluctuation_samples(
            coeff, beta, masses, bare.pes, CallCounter(), 256
        )
        energy, _, _ = raw(frames, 0)
        kappa, logk, action, raw_term = kappa_from_w(
            coeff, beta, masses, w, frames, energy, x_ts, e_ts, h_ts
        )
        result.update(
            {
                "kappa": float(kappa),
                "log_kappa": float(logk),
                "action": float(action),
                "raw": float(raw_term),
                "hill_hessian_calls": int(bare.hessian),
                "hill_displaced_gradients": int(bare.displaced_gradients),
            }
        )
    else:
        result["kappa"] = None
    result["coeff"] = coeff
    return result


def _unique_rows(x, tol=1e-8):
    keep = []
    for i in range(x.shape[0]):
        if keep and np.min(np.linalg.norm(x[keep] - x[i], axis=1)) < tol:
            continue
        keep.append(i)
    return np.asarray(keep, dtype=int)


def _best_ell(z, energy, grad, j_e, j_g):
    best = None
    for ell in length_grid_of(z, 8):
        try:
            packed = factor_block(z, energy, grad, float(ell), j_e, j_g)
        except np.linalg.LinAlgError:
            continue
        if best is None or packed["marginal"] > best["marginal"]:
            best = packed
    if best is None:
        raise np.linalg.LinAlgError("coupled factor")
    return best


def _fit_ard_gate(gate, scales):
    """Wrap ``mean_pes``. The stored rows stay in the unscaled coordinate."""
    z0 = np.array(gate.model.z, copy=True)
    e0 = np.array(gate.model.energy, copy=True)
    g0 = np.array(gate.model.gradient, copy=True)
    scales = np.asarray(scales, dtype=np.float64)
    ell_ref = float(np.exp(np.mean(np.log(scales))))
    ratio = np.repeat(ell_ref / scales, 3)
    model = ManifoldEnergyForce(z0.shape[1], jitter=1e-10)
    model.add(z0 * ratio, e0, g0 / ratio)
    model.fit_length_scale(length_grid_of(model.z, 6))

    def mean_pes(x, deriv, model=model, ratio=ratio):
        z = gate.to_z(x) * ratio
        hessian = deriv >= 2
        mean, grad_z, hess_z, _std = model.posterior(z, hessian=hessian, variance=False)
        grad_z = grad_z * ratio
        eq, gq = gate._quadratic(gate.to_z(x))
        energy = eq + mean
        grad = (gq + grad_z) * gate.sqrt_m
        hess = None
        if hessian:
            hess_z = hess_z * ratio[None, :, None] * ratio[None, None, :]
            hz = gate.h_z + hess_z
            hess = hz * (gate.sqrt_m[:, None] * gate.sqrt_m[None, :])
        if deriv < 1:
            return energy, None, None
        if deriv < 2:
            return energy, grad, None
        return energy, grad, hess

    gate.mean_pes = mean_pes
    return gate


def _nearest_segment_pes(x, nodes, gates, deriv, x_ts, masses):
    sm = np.sqrt(masses)
    zq = (x - x_ts) * sm
    owners = []
    for sel, piece in gates:
        zt = (nodes[sel] - x_ts) * sm
        dist = np.min(np.linalg.norm(zq[:, None, :] - zt[None, :, :], axis=-1), axis=1)
        owners.append(dist)
    owner = np.argmin(np.vstack(owners), axis=0)
    out_e = np.zeros(x.shape[0])
    out_g = np.zeros_like(x)
    out_h = np.zeros((x.shape[0], x.shape[1], x.shape[1])) if deriv >= 2 else None
    for s, (_sel, piece) in enumerate(gates):
        idx = np.where(owner == s)[0]
        if idx.size == 0:
            continue
        e, g, h = piece.mean_pes(x[idx], max(deriv, 0))
        out_e[idx] = e
        if deriv >= 1:
            out_g[idx] = g
        if deriv >= 2:
            out_h[idx] = h
    if deriv < 1:
        return out_e, None, None
    if deriv < 2:
        return out_e, out_g, None
    return out_e, out_g, out_h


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
        "mem_total": mem,
        "logical_cpus": int(os.cpu_count() or 0),
        "platform": os.uname().sysname + " " + os.uname().release,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "threads": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
        },
    }


def main():
    t_all = time.perf_counter()
    checked = _self_test()
    print("self_test", json.dumps(checked), flush=True)
    meta, pes, x_ts, e_ts, h_ts = load_problem()
    masses = pes.masses
    t_oracle = time.perf_counter()
    oracle = build_oracle(pes, x_ts, e_ts, h_ts)
    print("oracle_seconds", time.perf_counter() - t_oracle, flush=True)
    uniq = oracle["uniq"]
    H = oracle["H"]
    energy = oracle["energy"]
    grad = oracle["grad"]
    beta = float(oracle["beta"])
    global _QUERY, _H_QUERY
    _QUERY = uniq
    _H_QUERY = H
    stride = np.arange(0, uniq.shape[0], 4)
    rows = []
    done = set()
    if os.path.exists(os.path.join(tempfile.gettempdir(), "run5_rows.jsonl")):
        for line in open(os.path.join(tempfile.gettempdir(), "run5_rows.jsonl")):
            if line.strip():
                row = json.loads(line)
                rows.append(row)
                done.add(row["name"])

    def add(name, payload):
        if name in done:
            return
        payload = {"name": name, **payload}
        rows.append(payload)
        done.add(name)
        print(json.dumps(payload), flush=True)
        with open(
            os.path.join(tempfile.gettempdir(), "run5_rows.jsonl"), "a"
        ) as handle:
            handle.write(json.dumps(payload) + "\n")

    for label, idx in (
        ("library_33", stride),
        ("library_129", np.arange(uniq.shape[0])),
    ):
        if label in done:
            continue
        add(
            label,
            historical_library(
                x_ts, e_ts, h_ts, masses, uniq[idx], energy[idx], grad[idx], uniq, H
            ),
        )

    ml2 = {}
    for label, idx in (("ml2_33", stride), ("ml2_129", np.arange(uniq.shape[0]))):
        if label in done:
            continue
        gate = gate_on_rows(x_ts, e_ts, h_ts, masses, uniq[idx], energy[idx], grad[idx])
        packed, fit_info = maximize_block(
            gate.model.z, gate.model.energy, gate.model.gradient
        )
        install_factor(gate, packed)
        info = row_from_packed(packed, predict_gate(gate, uniq), H, idx.size, fit_info)
        ml2[label] = packed
        add(label, info)

    for label, idx in (("floor_33", stride), ("floor_129", np.arange(uniq.shape[0]))):
        if label in done:
            continue
        gate = gate_on_rows(x_ts, e_ts, h_ts, masses, uniq[idx], energy[idx], grad[idx])
        packed, fit_info = maximize_length_at_floor(
            gate.model.z, gate.model.energy, gate.model.gradient
        )
        install_factor(gate, packed)
        add(
            label,
            row_from_packed(packed, predict_gate(gate, uniq), H, idx.size, fit_info),
        )

    for label, idx, parent in (
        ("ard_33", stride, "ml2_33"),
        ("ard_129", np.arange(uniq.shape[0]), "ml2_129"),
    ):
        if label in done:
            continue
        gate = gate_on_rows(x_ts, e_ts, h_ts, masses, uniq[idx], energy[idx], grad[idx])
        scales, packed, gains, stopped, bounds = ard_lengths(
            gate.model.z,
            gate.model.energy,
            gate.model.gradient,
            ml2[parent]["j_e"],
            ml2[parent]["j_g"],
            ml2[parent]["ell"],
        )
        install_ard(gate, scales, ml2[parent]["j_e"], ml2[parent]["j_g"])
        pred = gate.mean_pes(uniq, 2)[2]
        cond = condition_number(packed["k1"])[0]
        add(
            label,
            {
                "cond": cond,
                "atom_length_scales": [float(v) for v in scales],
                "sigma2": float(packed["sigma2"]),
                "jitter_energy": float(ml2[parent]["j_e"]),
                "jitter_gradient": float(ml2[parent]["j_g"]),
                "noise_energy": float(ml2[parent]["j_e"] * packed["sigma2"]),
                "noise_gradient_z": float(ml2[parent]["j_g"] * packed["sigma2"]),
                "log_marginal": float(packed["marginal"]),
                "pass_gains": gains,
                "stopped_on_evidence": bool(stopped),
                "length_lower": float(bounds[0]),
                "length_upper": float(bounds[1]),
                "error": rel_frob(pred, H),
                "force_calls": int(idx.size),
                "n": int(idx.size),
                "flagged": False,
                "prior": "jeffreys_log",
                "evidence_threshold": 1.0,
            },
        )

    if "sexpat_33" not in done:
        add(
            "sexpat_33",
            sexpat_error(
                uniq[stride],
                energy[stride],
                grad[stride],
                uniq,
                H,
                x_ts,
                e_ts,
                h_ts,
                masses,
                None,
            ),
        )
    if "sexpat_129" not in done:
        add(
            "sexpat_129",
            sexpat_error(uniq, energy, grad, uniq, H, x_ts, e_ts, h_ts, masses, None),
        )

    best_perm, best_inv = find_mirror(uniq[0], uniq[-1], meta["symbols"])
    mirror = {
        "best_aligned_rmsd": best_perm["aligned"],
        "best_raw_rmsd": best_perm["raw"],
        "best_involution": bool(best_perm["involution"]),
        "best_perm": best_perm["perm"].tolist(),
        "involution_aligned_rmsd": None if best_inv is None else best_inv["aligned"],
        "involution_raw_rmsd": None if best_inv is None else best_inv["raw"],
        "involution_perm": None if best_inv is None else best_inv["perm"].tolist(),
    }
    chosen = best_inv if best_inv is not None else best_perm
    cperm = coord_perm_from_atoms(chosen["perm"])
    mirror["used_perm"] = chosen["perm"].tolist()
    mirror["used_involution"] = bool(
        np.all(chosen["perm"][chosen["perm"]] == np.arange(chosen["perm"].size))
    )
    if "mirror_permutation" not in done:
        add("mirror_permutation", mirror)
    if "sexpat_sym_33" not in done:
        add(
            "sexpat_sym_33",
            sexpat_error(
                uniq[stride],
                energy[stride],
                grad[stride],
                uniq,
                H,
                x_ts,
                e_ts,
                h_ts,
                masses,
                cperm,
            ),
        )
    if "sexpat_sym_129" not in done:
        add(
            "sexpat_sym_129",
            sexpat_error(uniq, energy, grad, uniq, H, x_ts, e_ts, h_ts, masses, cperm),
        )

    if "local_arc" not in done:
        add(
            "local_arc",
            local_segments(x_ts, e_ts, h_ts, masses, uniq, energy, grad, H, x_ts),
        )
    if "trust_ell" not in done:
        add(
            "trust_ell",
            trust_region(x_ts, e_ts, h_ts, masses, uniq, energy, grad, H, x_ts),
        )

    _eq, _gq, h_quad = quadratic_cart(uniq, x_ts, e_ts, h_ts, masses)
    _gs, g_saddle, _ = pes.raw(x_ts[None, :], 1)
    if "mean_saddle" not in done:
        add(
            "mean_saddle",
            {
                "force_calls": 0,
                "saddle_gradient_norm": float(np.linalg.norm(g_saddle)),
                "error": rel_frob(h_quad, H),
                "flagged": False,
            },
        )
    t_gfn1 = time.perf_counter()
    h_gfn1 = gfn1_hessian(pes.numbers, x_ts, pes.step)
    _eq, _gq, h_gfn1_path = quadratic_cart(uniq, x_ts, e_ts, h_gfn1, masses)
    if "mean_gfn1" not in done:
        add(
            "mean_gfn1",
            {
                "force_calls": int(2 * x_ts.size),
                "step": float(pes.step),
                "step_flagged": True,
                "seconds": time.perf_counter() - t_gfn1,
                "hessian_difference_from_gfn2": float(
                    np.linalg.norm(h_gfn1 - h_ts) / np.linalg.norm(h_ts)
                ),
                "error": rel_frob(h_gfn1_path, H),
                "flagged": False,
            },
        )
    for label, idx in (
        ("residual_gfn1_33", stride),
        ("residual_gfn1_129", np.arange(uniq.shape[0])),
    ):
        if label in done:
            continue
        gate = gate_on_rows(
            x_ts, e_ts, h_gfn1, masses, uniq[idx], energy[idx], grad[idx]
        )
        packed, fit_info = maximize_block(
            gate.model.z, gate.model.energy, gate.model.gradient
        )
        install_factor(gate, packed)
        add(
            label,
            row_from_packed(packed, predict_gate(gate, uniq), H, idx.size, fit_info),
        )

    ranked = []
    for row in rows:
        err = row.get("error")
        if not err or row.get("flagged"):
            continue
        ranked.append((err["median"], row["name"]))
    ranked.sort()
    best_name = ranked[0][1]
    kind = {
        "ml2_33": "ml2",
        "ml2_129": "ml2",
        "floor_33": "floor",
        "floor_129": "floor",
        "ard_33": "ard",
        "ard_129": "ard",
        "sexpat_33": "sexpat",
        "sexpat_129": "sexpat",
        "sexpat_sym_33": "sexpat_sym",
        "sexpat_sym_129": "sexpat_sym",
        "local_arc": "local",
        "trust_ell": "trust",
        "mean_saddle": "mean_saddle",
        "mean_gfn1": "mean_gfn1",
        "residual_gfn1_33": "residual_gfn1",
        "residual_gfn1_129": "residual_gfn1",
    }[best_name]
    static = {"gfn1_hessian": h_gfn1, "coord_perm": cperm}
    print("best", best_name, kind, flush=True)
    t_coupled = time.perf_counter()
    coupled = run_coupled(kind, pes.raw, x_ts, e_ts, h_ts, masses, beta, static)
    coupled_wall = time.perf_counter() - t_coupled
    coeff = coupled.pop("coeff")
    coupled["wall_seconds"] = coupled_wall
    coupled["best_static"] = best_name
    reference_kappa = float(oracle["kappa"])
    if coupled.get("kappa") is not None:
        coupled["kappa_relative"] = float(
            (coupled["kappa"] - reference_kappa) / reference_kappa
        )
    else:
        coupled["kappa_relative"] = None

    out = {
        "self_test": checked,
        "kappa_ceiling": KAPPA_CEILING,
        "roundoff": ROUND_OFF,
        "eta": ETA,
        "reference_kappa": reference_kappa,
        "reference_log_kappa": float(oracle["log_kappa"]),
        "reference_action": float(oracle["action"]),
        "reference_raw": float(oracle["raw"]),
        "rows": rows,
        "ranking": [{"name": n, "median": m} for m, n in ranked],
        "coupled": {k: v for k, v in coupled.items()},
        "hardware": hardware(),
        "wall_seconds": time.perf_counter() - t_all,
        "scipy": __import__("scipy").__version__,
    }
    # coeff is large and not needed in the report.
    del coeff
    text = json.dumps(out)
    open(OUT_JSON, "w").write(text)
    print("FINAL_WALL", out["wall_seconds"], flush=True)
    print("BEST", best_name, "coupled_converged", coupled["converged"], flush=True)


if __name__ == "__main__":
    main()
