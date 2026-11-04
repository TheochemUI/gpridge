# SPDX-License-Identifier: MIT
"""True-action minimisation for a spectral instanton.

The posterior Hessian does not by itself keep the Newton iteration on the
delocalised instanton: that stationary point of the surrogate is the saddle,
where the true residual is also small. The search therefore minimises the
true action with its true gradient. A limited-memory BFGS builds the
curvature from those gradients. One true-Hessian Newton step is used only
when the gradient iteration has not reached the uncoupled tolerance.
The GP is trained on the gradients the search already paid for.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .spectral.cc_galerkin import (
    cc_grid,
    cosine_at,
    dealias_M,
    galerkin_cc,
    newton_cc,
    rigid_generators_cc,
)
from .spectral.spectral import CallCounter, kinetic_integrals

from gpr_optim.instanton.solve import TruePotential


def _pack(coeff, beta, masses, e_ts, quad_m, energy, grad):
    weights = cc_grid(quad_m, beta)[2]
    kinetic, b_int = kinetic_integrals(coeff, beta, masses)

    def pes_cached(xx, deriv):
        return energy, grad, None

    residual, _, _, _ = galerkin_cc(
        coeff, beta, masses, pes_cached, CallCounter(), False, quad_m
    )
    q = rigid_generators_cc(coeff, beta, masses, quad_m)
    rr = residual.reshape(-1)
    if q.shape[1]:
        rr = rr - q @ (q.T @ rr)
    action = float(np.sum(weights * (energy - e_ts)) + kinetic)
    sqrt_m = np.sqrt(masses)
    gmax = float(np.max(np.abs(rr.reshape(coeff.shape) / sqrt_m)))
    return action, rr, gmax, b_int


def minimize_action(raw, coeff, beta, masses, e_ts, tol, maxiter=60):
    """L-BFGS-B on the true action. Returns coeff, history, gradient calls."""
    coeff = np.array(coeff, dtype=np.float64, copy=True)
    quad_m = dealias_M(coeff.shape[0])
    shape = coeff.shape
    history = []
    cache = {"z": None, "out": None}
    batches = {"n": 0}

    def evaluate(z):
        key = z.tobytes()
        if cache["z"] == key:
            return cache["out"]
        batches["n"] += 1
        c = z.reshape(shape)
        theta, _, _ = cc_grid(quad_m, beta)
        x = cosine_at(c, theta)
        energy, grad, _ = raw(x, 1)
        action, rr, gmax, b_int = _pack(c, beta, masses, e_ts, quad_m, energy, grad)
        cache["z"] = key
        cache["out"] = (action, rr, gmax, b_int, x, energy, grad)
        return cache["out"]

    def fun(z):
        return evaluate(z)[0]

    def jac(z):
        return evaluate(z)[1]

    def callback(z):
        action, _rr, gmax, b_int, _x, _e, _g = evaluate(z)
        history.append(
            {
                "iter": len(history),
                "action": action,
                "true_residual": gmax,
                "b_int": b_int,
                "gradient": int(
                    cosine_at(z.reshape(shape), cc_grid(quad_m, beta)[0]).shape[0]
                ),
            }
        )

    res = minimize(
        fun,
        coeff.reshape(-1),
        jac=jac,
        method="L-BFGS-B",
        callback=callback,
        options={
            "maxiter": int(maxiter),
            "ftol": 1e-18,
            "gtol": 1e-12,
            "maxfun": int(maxiter) * 20,
        },
    )
    coeff = res.x.reshape(shape)
    action, _rr, gmax, b_int, x, energy, grad = evaluate(res.x)
    # One geometry batch per distinct vector. scipy may probe extra points;
    # the cache makes each distinct vector a single true gradient batch.
    n_batch = int(x.shape[0])
    return {
        "coeff": coeff,
        "action": action,
        "true_residual": gmax,
        "b_int": b_int,
        "message": str(res.message),
        "iterations": int(res.nit),
        "gradient_batches": int(batches["n"]),
        "gradient": int(batches["n"]) * n_batch,
        "nodes": x,
        "energy": energy,
        "grad": grad,
        "history": history,
    }


def polish_hessian(raw, coeff, beta, masses, step, cap=0.15):
    """One bordered Newton step with the true Hessian. Returns coeff and calls."""
    pot = TruePotential(raw, step=step)
    coeff, hist = newton_cc(
        coeff,
        beta,
        masses,
        pot.pes,
        CallCounter(),
        0.0,
        1,
        cap,
        dealias_M(coeff.shape[0]),
    )
    return coeff, pot.as_dict(), hist
