#!/usr/bin/env python3
"""Head-to-head cokriging variants on the malonaldehyde instanton.

The energy-force posterior Hessian is the baseline and is not rewritten.
Oracle cost counts every GFN2 force evaluation, and a Hessian costs the
2·3N displaced forces that build it.
"""

from __future__ import annotations

import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

from gpr_optim.instanton.cokriging import (
    JointEFH,
    check_fourth_order,
    check_posterior_mean,
)
from gpr_optim.instanton.gate import Gate
from gpr_optim.instanton.gfn2 import GFN2
from gpr_optim.instanton.solve import TruePotential, kappa_from_w
from gpr_optim.instanton.spectral.cc_galerkin import dealias_M, newton_cc
from gpr_optim.instanton.spectral.spectral import (
    CallCounter,
    _unique_fold,
    fluctuation_samples,
    imaginary_mode,
    initial_coefficients,
    kinetic_integrals,
)

KB = 3.1668152e-6
REF_KAPPA = 702.211630426039


def rel_frob(hm, ht):
    out = []
    for i in range(hm.shape[0]):
        den = np.linalg.norm(ht[i])
        out.append(float(np.linalg.norm(hm[i] - ht[i]) / max(den, 1e-30)))
    arr = np.asarray(out)
    return {
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def true_hessians(raw, frames, step):
    """Central-difference Hessians. Cost is 2·d forces per bead."""
    n, d = frames.shape
    eye = np.eye(d)
    acc = np.zeros((n, d, d))
    for a in range(d):
        _, gp, _ = raw(frames + step * eye[a], 1)
        _, gm, _ = raw(frames - step * eye[a], 1)
        acc[:, a, :] = (gp - gm) / (2.0 * step)
    acc = 0.5 * (acc + np.transpose(acc, (0, 2, 1)))
    return acc, 2 * d * n


def quad_hessian(gate, x):
    z = gate.to_z(x)
    hz = gate.h_z
    # Cartesian H = S H_z S, constant saddle piece plus nothing.
    return (hz * (gate.sqrt_m[:, None] * gate.sqrt_m[None, :]))[None, :, :] * np.ones(
        (z.shape[0], 1, 1)
    )


def modes_of(gate, n_mode):
    evals, vecs = np.linalg.eigh(gate.h_z)
    order = np.argsort(evals)
    vecs = vecs[:, order[:n_mode]]
    # z-vectors, unit. Cartesian step dx = v / sqrt(m).
    cart = vecs / gate.sqrt_m[:, None]
    cart /= np.linalg.norm(cart, axis=0, keepdims=True)
    return cart.T  # (n_mode, d) Cartesian unit vectors


def fit_baseline(raw, x_ts, e_ts, h_ts, masses, sites):
    gate = Gate(
        raw,
        x_ts,
        e_ts,
        np.zeros_like(x_ts),
        h_ts,
        masses,
        tau=1e-5,
        hess_step=1e-4,
        budget=512,
    )
    gate.observe_true(sites)
    return gate


def predict_baseline(gate, frames):
    _e, _g, h = gate.mean_pes(frames, 2)
    return h


def variant_b(raw, x_ts, e_ts, h_ts, masses, sites, extra_sites, directions, eps):
    gate = fit_baseline(raw, x_ts, e_ts, h_ts, masses, sites)
    calls = sites.shape[0]
    cloud = []
    for point in extra_sites:
        for direction in directions:
            cloud.append(point + eps * direction)
            cloud.append(point - eps * direction)
    if cloud:
        gate.observe_true(np.vstack(cloud))
        calls += len(cloud)
    return gate, calls


def variant_a(
    raw,
    x_ts,
    e_ts,
    h_ts,
    masses,
    sites,
    full_sites,
    hvp_sites,
    directions,
    eps,
    h_true_full,
    h_true_hvp,
):
    """Joint model on residuals. full_sites use projected Hessians; hvp_sites use vᵀHv."""
    gate = Gate(
        raw,
        x_ts,
        e_ts,
        np.zeros_like(x_ts),
        h_ts,
        masses,
        tau=1e-5,
        hess_step=1e-4,
        budget=512,
    )
    energy, grad, _ = gate.collect_true(sites)
    # Residual targets.
    z = gate.to_z(sites)
    eq, gq = gate._quadratic(z)
    gres = grad / gate.sqrt_m - gq
    eres = energy - eq
    model = JointEFH(masses.size)
    model.add_ef(z, eres, gres)
    calls = sites.shape[0]
    sm = gate.sqrt_m
    hw_modes = modes_of(gate, 4)

    def attach(point):
        nonlocal calls
        zz = gate.to_z(point[None, :])[0]
        dist = np.linalg.norm(model.points - zz, axis=1)
        loc = int(np.argmin(dist))
        if dist[loc] > 1e-6:
            energy_p, grad_p, _ = raw(point[None, :], 1)
            z_p = gate.to_z(point[None, :])
            eq_p, gq_p = gate._quadratic(z_p)
            model.add_ef(z_p, energy_p - eq_p, grad_p / gate.sqrt_m - gq_p)
            loc = model.points.shape[0] - 1
            calls += 1
        return loc, zz

    # Projected Hessian from the supplied true Hessians (Cartesian).
    for point, Ht in zip(full_sites, h_true_full):
        zz = gate.to_z(point[None, :])[0]
        Hz = Ht / (sm[:, None] * sm[None, :]) - gate.h_z
        loc, zz = attach(point)
        vecs = []
        for direction in hw_modes:
            vz = (
                direction * sm
            )  # cart unit -> z vector direction*sqrt(m), then normalize
            vz = vz / np.linalg.norm(vz)
            vecs.append(vz)
        for a in range(len(vecs)):
            for b in range(a, len(vecs)):
                val = float(vecs[a] @ Hz @ vecs[b])
                model.add_form(loc, vecs[a], vecs[b], val)
        calls += 2 * masses.size  # one true Hessian
    for point, Ht in zip(hvp_sites, h_true_hvp):
        Hz = Ht / (sm[:, None] * sm[None, :]) - gate.h_z
        loc, _zz = attach(point)
        for direction in directions:
            vz = direction * sm
            vz = vz / np.linalg.norm(vz)
            model.add_form(loc, vz, vz, float(vz @ Hz @ vz))
            calls += 2  # one HVP, two forces
    ell = np.geomspace(2.0, 16.0, 3)
    noise = (1e-4, 1e-3)
    try:
        model.fit(ell, noise)
    except np.linalg.LinAlgError as exc:
        return None, calls, str(exc)

    def predict(frames):
        zz = gate.to_z(frames)
        Hz = model.predict_hessian(zz) + gate.h_z
        return Hz * (sm[:, None] * sm[None, :])

    return predict, calls, model


def variant_c(gate_ef, frames_train, h_true, h_mean, masses, angles):
    """Diagonal coregionalization on the lowest saddle-mode curvatures."""
    sm = np.sqrt(masses)
    evals, vecs = np.linalg.eigh(gate_ef.h_z)
    order = np.argsort(evals)[:4]
    basis = vecs[:, order]
    # coefficients of residual Hessian
    n = frames_train.shape[0]
    coef = []
    for i in range(n):
        Hz = h_true[i] / (sm[:, None] * sm[None, :]) - h_mean[i] / (
            sm[:, None] * sm[None, :]
        )
        block = basis.T @ Hz @ basis
        coef.append(block[np.triu_indices(4)])
    coef = np.asarray(coef)
    ang = np.asarray(angles, dtype=np.float64)
    # Shared length, independent scalar GPs. Noise 1e-8 relative.
    ell = 0.4

    def kernel(a, b):
        dlt = a[:, None] - b[None, :]
        # periodic on the half-orbit angle in [0, pi]
        dlt = np.pi - np.abs(np.abs(dlt) - np.pi)
        return np.exp(-0.5 * (dlt / ell) ** 2)

    K = kernel(ang, ang)
    K.flat[:: K.shape[0] + 1] += 1e-6
    chol, lower = cho_factor_safe(K)
    alpha = np.linalg.solve(K, coef) if False else None
    from scipy.linalg import cho_solve

    alpha = cho_solve((chol, lower), coef, check_finite=False)
    cond = float(np.linalg.cond(K))

    def predict(frames, ang_q, h_base):
        kq = kernel(np.asarray(ang_q), ang)
        pred = kq @ alpha  # (nq, 10)
        sml = sm
        out = np.array(h_base, copy=True)
        iu = np.triu_indices(4)
        for q in range(frames.shape[0]):
            block = np.zeros((4, 4))
            block[iu] = pred[q]
            block = block + block.T - np.diag(np.diag(block))
            Hz = basis @ block @ basis.T
            out[q] = out[q] + Hz * (sml[:, None] * sml[None, :])
        return out

    return predict, cond, 0


def cho_factor_safe(K):
    from scipy.linalg import cho_factor

    return cho_factor(K, lower=True, check_finite=False)


def short_orbit(raw, x_ts, e_ts, h_ts, masses, beta, make_gate, tol=1e-4):
    """Four outer passes at K=8. Reports whether the true residual falls and b stays up."""
    mode, _ = imaginary_mode(h_ts, masses)
    coeff = initial_coefficients(x_ts, mode, masses, beta, 0.6, 8)
    _k, b0 = kinetic_integrals(coeff, beta, masses)
    history = []
    quad = dealias_M(8)
    for outer in range(4):
        gate = make_gate(coeff, quad)
        coeff, hist = newton_cc(
            coeff,
            beta,
            masses,
            gate.mean_pes,
            CallCounter(),
            tol,
            3,
            0.25,
            quad,
            0.4 * b0,
        )
        from gpr_optim.instanton.outer import projected_residual, _true_pes

        true_res = projected_residual(coeff, beta, masses, _true_pes(raw), quad)
        _k, b_int = kinetic_integrals(coeff, beta, masses)
        history.append(
            {
                "outer": outer,
                "gp_residual": hist[-1]["residual"],
                "true_residual": true_res,
                "b_int": b_int,
                "rejected": any(row.get("line_search") == "rejected" for row in hist),
            }
        )
        # retrain material is inside the next make_gate
    return history


def main():
    t0 = time.perf_counter()
    fourth = check_fourth_order()
    posterior_fd = check_posterior_mean(1e-5)
    meta_path = os.path.join(os.path.dirname(__file__), "data", "malo.json")
    meta = json.loads(open(meta_path).read())
    pes = GFN2(meta["symbols"], uhf=0, step=1e-4)
    data = os.path.join(os.path.dirname(__file__), "data")
    x_ts = np.loadtxt(os.path.join(data, "malo_saddle_x.txt"))
    e_ts = float(np.loadtxt(os.path.join(data, "malo_saddle_e.txt")))
    h_ts = np.loadtxt(os.path.join(data, "malo_saddle_h.txt"))
    masses = pes.masses
    beta = 1.0 / (KB * 100.0)
    mode, curv = imaginary_mode(h_ts, masses)
    coeff = initial_coefficients(x_ts, mode, masses, beta, 0.6, 8)
    bare = TruePotential(pes.raw, step=1e-4)
    for k, tol, iters, cap in ((8, 1e-6, 8, 0.25), (14, 1e-7, 6, 0.15)):
        grown = np.zeros((k, coeff.shape[1]))
        grown[: coeff.shape[0]] = coeff
        coeff, _hist = newton_cc(
            grown, beta, masses, bare.pes, CallCounter(), tol, iters, cap, dealias_M(k)
        )
    w, frames = fluctuation_samples(coeff, beta, masses, bare.pes, CallCounter(), 256)
    energy, _, _ = bare.pes(frames, 0)
    kappa, _logk, action, raw_term = kappa_from_w(
        coeff, beta, masses, w, frames, energy, x_ts, e_ts, h_ts
    )
    uniq, _, _ = _unique_fold(frames)
    H_true, hess_calls = true_hessians(pes.raw, uniq, 1e-4)
    # Angles of the unique half, 0..pi.
    angles = np.linspace(0.0, np.pi, uniq.shape[0])
    stride = uniq[::4]
    turning = uniq[[0, -1]]
    directions = modes_of(
        Gate(pes.raw, x_ts, e_ts, np.zeros_like(x_ts), h_ts, masses), 4
    )
    # Baseline on the stride and on every unique bead.
    base_s = fit_baseline(pes.raw, x_ts, e_ts, h_ts, masses, stride)
    err_base_s = rel_frob(predict_baseline(base_s, uniq), H_true)
    base_all = fit_baseline(pes.raw, x_ts, e_ts, h_ts, masses, uniq)
    err_base_all = rel_frob(predict_baseline(base_all, uniq), H_true)
    # (b) force differences at the two turning points and at the four worst baseline beads.
    worst = np.argsort(
        [
            np.linalg.norm(predict_baseline(base_s, uniq[i : i + 1])[0] - H_true[i])
            for i in range(uniq.shape[0])
        ]
    )[::-1][:4]
    extra = np.vstack([turning, uniq[worst]])
    gate_b, calls_b = variant_b(
        pes.raw, x_ts, e_ts, h_ts, masses, stride, extra, directions, 0.03
    )
    err_b = rel_frob(predict_baseline(gate_b, uniq), H_true)
    # (a) joint model. Full projected H at turning points, HVPs on the four worst.
    # Build true H slices.
    turn_idx = [0, uniq.shape[0] - 1]
    pred_a, calls_a, model_a = variant_a(
        pes.raw,
        x_ts,
        e_ts,
        h_ts,
        masses,
        stride,
        uniq[turn_idx],
        uniq[worst],
        directions[:3],
        0.03,
        H_true[turn_idx],
        H_true[worst],
    )
    if pred_a is None:
        err_a = None
        cond_a = None
    else:
        err_a = rel_frob(pred_a(uniq), H_true)
        cond_a = {
            "cond": model_a.cond,
            "cond_scaled": model_a.cond_scaled,
            "sigma_e": model_a.sigma_e,
            "sigma_f": model_a.sigma_f,
            "sigma_h": model_a.sigma_h,
            "length_scale": model_a.length_scale,
        }
    # (c) discrepancy on top of the stride E,F mean, using the same full Hessians at turning+worst.
    h_mean = predict_baseline(base_s, np.vstack([uniq[turn_idx], uniq[worst]]))
    h_obs = np.vstack([H_true[turn_idx], H_true[worst]])
    ang_obs = np.concatenate([angles[turn_idx], angles[worst]])
    pred_c, cond_c, _ = variant_c(
        base_s, np.vstack([uniq[turn_idx], uniq[worst]]), h_obs, h_mean, masses, ang_obs
    )
    # h_base on all uniq is the E,F prediction
    err_c = rel_frob(pred_c(uniq, angles, predict_baseline(base_s, uniq)), H_true)
    wall = time.perf_counter() - t0
    out = {
        "fourth_order": fourth,
        "posterior_fd_max_abs": posterior_fd if False else check_posterior_mean(1e-5),
        "reference_kappa": kappa,
        "reference_raw": raw_term,
        "reference_action": action,
        "reference_published": REF_KAPPA,
        "oracle_hessian_force_calls": hess_calls,
        "baseline_stride": {
            "beads": int(stride.shape[0]),
            "force_calls": int(stride.shape[0]),
            "error": err_base_s,
            "length_scale": base_s.model.length_scale,
        },
        "baseline_all": {
            "beads": int(uniq.shape[0]),
            "force_calls": int(uniq.shape[0]),
            "error": err_base_all,
            "length_scale": base_all.model.length_scale,
        },
        "variant_b": {
            "force_calls": int(calls_b),
            "error": err_b,
            "length_scale": gate_b.model.length_scale,
        },
        "variant_a": {
            "force_calls": int(calls_a),
            "error": err_a,
            "conditioning": cond_a,
        },
        "variant_c": {"force_calls": int(calls_b), "error": err_c, "cond": cond_c},
        "wall_seconds": wall,
    }
    # The (c) force calls equal the Hessian sites we already paid in the oracle, plus the stride gradients.
    out["variant_c"]["force_calls"] = int(
        stride.shape[0] + 2 * masses.size * (len(turn_idx) + len(worst))
    )
    print(json.dumps(out))


if __name__ == "__main__":
    main()
