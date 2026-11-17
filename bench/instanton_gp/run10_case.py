#!/usr/bin/env python3
"""Run 10. Spectral instanton of malonaldehyde, GFN2-xTB at 100 K, direct and surrogate searches.

Inputs. bench/instanton_gp/runs/run10/logs/inputs-arrays.json and inputs.json (run10_inputs.py) hold the
saddle refined at SCC accuracy a = η, its five-point Hessian at h*, the
gradient noise δ and β. data/malo-bead-reference.json (reference_ladder.py)
holds the bead reference for ln κ and the bar B. Both precede every
spectral run.

Noise floor. An error of δ in every gradient component moves the Galerkin
residual r_k = spring + Σ_i w_i cos(k θ_i) g_i by at most δ Σ_i w_i = β δ.
In the mass-weighted max norm of every test below that is
ρ = β δ / sqrt(min m). A test below ρ is not resolvable.

Newton. Rung K solves the projected Galerkin equations on the 2K+1
Clenshaw–Curtis nodes. A trial step is halved while α gmax > ρ, the
change in the residual that a step of length α predicts, and accepted
once the true residual falls by more than a relative sqrt(ε). The rung is
converged at gmax ≤ ρ, or at its noise floor: a step whose Jacobian holds
true Hessians at every node is not accepted.

  direct  Five-point Hessians at h* (fdstep.hessians) build the Jacobian.
          It is kept while its steps are accepted (chord Newton) and
          rebuilt at the current nodes when one is not.
  gp      Node i carries a Hessian B_i, and the Jacobian is built from
          the B_i as the direct one is from true Hessians. At the start of
          a rung the Orbit10 surrogate takes in the true energies and
          gradients of the first nodes and fits its length, once a rung.
          A node within the resolvable step (run10_gp.resolvable_step)
          of a final node of the last rung keeps that node's B_i. The
          others start from the saddle Hessian plus the posterior-mean
          Hessian. An accepted step
          updates B_i by PSB on its secant (s_i, y_i) when
          ||y_i - B_i s_i||_∞ > 2δ, more than two gradient errors of δ
          can make. A node that moves farther than the resolvable step no
          longer counts as holding its five-point Hessian. A step that is
          not accepted buys, at each node, a five-point Hessian-vector
          product along the node's displacement, four gradients, and PSB
          makes B_i agree with it. A node that has had one since the last
          accepted step gets its five-point Hessian instead. Once every
          node holds its five-point Hessian the Jacobian is the direct
          one, and a step that is still not accepted is the noise floor.

Ladder. K = 2, 4, 8, ... Rung K is the top rung once its orbit, padded with
zeros to 2K, has a true residual on the 2K nodes of at most
max(ρ, residual at K): the modes K to 2K-1 are then under the noise. The
padded nodes are the first residual of the next rung. Their even nodes are
the final nodes of K, whose gradients they reuse (Ladder.pad).

Seed. The K = 2 orbit x_ts + A v cos θ along the unit Cartesian unstable
mode v. The projected residual along v changes sign between the collapsed
saddle and the instanton amplitude. A starts at h* and doubles until the
sign changes, at most 53 times, the doublings from h* to h*/u. The bracket
is bisected to a width of h*. The orbit length of the cosine with A = h*
is the floor below which a trial is the saddle and not the instanton.

Rate. ln κ = Hill raw + ½ log(2π b) + log_rot + log_2sinh − S on a grid of
nq frames, from five-point Hessians at h* and energies at the nq/2 + 1
frames of the fold (run9_case.ln_kappa). Three ladders, each stopped at
a bound of T:

  section  Hill sections M = 2, 4, 8, ... on one grid, M ≤ nq/4.
  grid     nq = 4M, 8M, 16M, ... at the section M.
  path     the orbits K/8, K/4, K/2 and K of the top rung at (nq, M).

The remainder of a ladder L_1, ..., L_n with steps d_j = L_j − L_{j−1} is
the geometric tail |d_n| r / (1 − r), r the larger of the last two step
ratios, when the last three steps share a sign and contract strictly.
Otherwise it is the larger of the last two |d_j|, the noise-floor bound.
A ladder whose last three |d_j| do not fall is not converging. It stops
there, and its bound enters U as it stands.

Budget. Probes at the certified (nq, M) on the surrogate orbit:

  step   the rate at h*/2 and 2h*, orbit and saddle Hessians both;
  scc    the rate at a = η/10 and η/100, with the saddle refined and the
         orbit converged again at each;
  orbit  the rate after one more Newton step with true Hessians, and the
         rate on the direct orbit of the same K, the direct ladder
         extended to it when it stopped lower.

Each term is the largest deviation from the run. U is the sum of the six
terms. The ladders start at T = B/6, an equal share of the bar. When
U > B and the probe terms sum to P < B, the ladders are certified again
at the smaller of T and (B − P)/3, the share the probes leave, and the
probes are repeated once at the new (nq, M). The run passes when U ≤ B,
its error inside the bar, and |L − L_ref| ≤ U + B, agreement with the
reference within the two budgets. U is also compared with 1e-7, the bar
of run 8 that run 9 replaced. The reference cannot test agreement closer
than its own B.

Reproduction, from the repository root (eight logical CPUs):

    python3 bench/instanton_gp/run10_case.py main
    python3 bench/instanton_gp/run10_case.py search --method gp --serial --out DIR
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time

# BLAS reads its thread count when numpy first loads it.
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [
    os.path.join(ROOT, "python"),
    os.path.join(ROOT, "python", "gpr_optim", "instanton", "spectral"),
    HERE,
]

import arrays  # noqa: E402
import provenance  # noqa: E402
from gpr_optim.instanton.spectral.cc_galerkin import (  # noqa: E402
    _bordered_step,
    cc_grid,
    cosine_at,
    dealias_M,
    galerkin_cc,
    rigid_generators_cc,
)
from gpr_optim.instanton import fdstep  # noqa: E402
from gpr_optim.instanton.gfn2 import GFN2, GFN2Pool  # noqa: E402
from run5_case import coord_perm_from_atoms  # noqa: E402
from run6_case import (  # noqa: E402
    bond_length,
    grow,
    mode_permutation,
    nodes_of,
    orbit_length_of,
)
from run9_case import _orbit_factors, ln_kappa  # noqa: E402
from run10_gp import Orbit10, psb, resolvable_step  # noqa: E402
from run10_inputs import refine_saddle  # noqa: E402
from gpr_optim.instanton.spectral.spectral import (  # noqa: E402
    CallCounter,
    _scatter_fold,
    cosine_path,
    imaginary_mode,
    initial_coefficients,
    kinetic_integrals,
)

LOGS = os.path.join(HERE, "runs", "run10", "logs")
REFERENCE = os.path.join(HERE, "data", "malo-bead-reference.json")
MACHINE_EPS = 2.0**-52
UNIT_ROUNDOFF = 2.0**-53
SQRT_EPS = math.sqrt(MACHINE_EPS)
BUDGET_TERMS = ("section", "grid", "path", "step", "scc", "orbit")
LADDER_TERMS = BUDGET_TERMS[:3]
PROBE_TERMS = BUDGET_TERMS[3:]
# The reference ladder's probes: half and twice the step, one and two decades below a.
STEP_PROBES = (0.5, 2.0)
SCC_PROBES = (0.1, 0.01)
# The run 8 bar, run8_case.LN_TOL, reported beside B. Run 9 replaced it.
RUN8_BAR = 1e-7
SEED_DOUBLINGS = 53


class Log:
    def __init__(self, path):
        self.path = path
        if path is not None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w").close()

    def __call__(self, text):
        print(text, flush=True)
        if self.path is not None:
            with open(self.path, "a") as handle:
                handle.write(text + "\n")


def load():
    z = arrays.load(os.path.join(LOGS, "inputs-arrays.json"))
    meta = json.load(open(os.path.join(LOGS, "inputs.json")))
    ref = json.load(open(REFERENCE))
    if not ref.get("complete"):
        raise RuntimeError("the reference ladder has not finished")
    inp = {
        "x_ts": z["x_ts"],
        "e_ts": float(z["e_ts"]),
        "g_ts": z["g_ts"],
        "h_ts": z["h_ts"],
        "masses": z["masses"],
        "step": float(z["step"]),
        "accuracy": float(z["scc_accuracy"]),
        "beta": float(z["beta"]),
        "eta": float(meta["eta"]),
        "delta": float(meta["noise"]["value"]),
        "symbols": json.load(open(os.path.join(HERE, "data", "malo.json")))["symbols"],
        "bar": float(ref["bar"]),
        "reference_ln": float(ref["reference"]["ln"]),
    }
    inp["rho"] = inp["beta"] * inp["delta"] / math.sqrt(float(np.min(inp["masses"])))
    return inp


class ExactCache:
    """Energies and gradients keyed by the bytes of the geometry. A miss is one tblite call."""

    def __init__(self, raw, d):
        self.raw = raw
        self.d = int(d)
        self.store = {}
        self.misses = 0
        self.hits = 0
        self.seconds = 0.0
        self.purpose = "search"
        self.by_purpose = {}

    def __call__(self, x, deriv):
        x = np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(-1, self.d))
        keys = [row.tobytes() for row in x]
        todo = {}
        for i, key in enumerate(keys):
            if key not in self.store and key not in todo:
                todo[key] = i
        if todo:
            t0 = time.perf_counter()
            energy, grad, _ = self.raw(x[list(todo.values())], 1)
            self.seconds += time.perf_counter() - t0
            for j, key in enumerate(todo):
                self.store[key] = (float(energy[j]), np.array(grad[j], copy=True))
            self.misses += len(todo)
            self.by_purpose[self.purpose] = self.by_purpose.get(self.purpose, 0) + len(
                todo
            )
        self.hits += len(keys) - len(todo)
        energy = np.array([self.store[key][0] for key in keys])
        if deriv < 1:
            return energy, None, None
        return energy, np.vstack([self.store[key][1] for key in keys]), None

    def verify(self, x):
        """Evaluate the geometries ``x`` again and compare the stored ones bit for bit."""
        x = np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(-1, self.d))
        keys = [row.tobytes() for row in x]
        stored = [i for i, key in enumerate(keys) if key in self.store]
        same = True
        if stored:
            energy, grad, _ = self.raw(x[stored], 1)
            same = all(
                energy[j] == self.store[keys[i]][0]
                and np.array_equal(grad[j], self.store[keys[i]][1])
                for j, i in enumerate(stored)
            )
        return {
            "checked": len(stored),
            "missing": len(keys) - len(stored),
            "identical": bool(same),
        }

    def counts(self):
        return {
            "misses": int(self.misses),
            "hits": int(self.hits),
            "by_purpose": dict(self.by_purpose),
            "tblite_seconds": float(self.seconds),
        }


@contextlib.contextmanager
def purpose(raw, name):
    old = raw.purpose
    raw.purpose = name
    try:
        yield
    finally:
        raw.purpose = old


def project(coeff, beta, masses, grad, hess=None):
    """Projected Galerkin residual, its max mass-weighted norm, and the Jacobian when ``hess`` is given."""
    m = dealias_M(coeff.shape[0])

    def pes(x, deriv):
        return np.zeros(x.shape[0]), grad, hess

    residual, jac, _, _ = galerkin_cc(
        coeff, beta, masses, pes, CallCounter(), hess is not None, m
    )
    q = rigid_generators_cc(coeff, beta, masses, m)
    r = residual.reshape(-1)
    if q.shape[1]:
        r = r - q @ (q.T @ r)
    gmax = float(np.max(np.abs(r.reshape(coeff.shape) / np.sqrt(masses))))
    return r, gmax, jac, q


def line_search(raw, coeff, step, gmax, beta, masses, rho, b_min):
    """Halve from the full step while α gmax > ρ. Accept a fall of more than a relative sqrt(ε)."""
    alpha = 1.0
    tried = []
    while alpha * gmax > rho:
        trial = coeff + alpha * step.reshape(coeff.shape)
        if kinetic_integrals(trial, beta, masses)[1] < b_min:
            tried.append({"alpha": alpha, "collapsed": True})
            alpha *= 0.5
            continue
        nodes = nodes_of(trial, beta)
        energy, grad, _ = raw(nodes, 1)
        r, g_t, _, q = project(trial, beta, masses, grad)
        tried.append({"alpha": alpha, "residual": g_t})
        if g_t < gmax * (1.0 - SQRT_EPS):
            return {
                "coeff": trial,
                "nodes": nodes,
                "energy": energy,
                "grad": grad,
                "r": r,
                "gmax": g_t,
                "q": q,
                "alpha": alpha,
                "tried": tried,
            }
        alpha *= 0.5
    return {"coeff": None, "tried": tried}


def displacement_at_nodes(coeff, step, beta):
    theta, _, _ = cc_grid(dealias_M(coeff.shape[0]), beta)
    return cosine_at(step.reshape(coeff.shape), theta)


def hessian_vector(raw, nodes, v, h):
    """Five-point derivative of the gradient along the unit rows of ``v``, four gradients a node."""
    pts = np.concatenate([nodes + (o * h) * v for o in (1.0, -1.0, 2.0, -2.0)])
    _, g, _ = raw(pts, 1)
    g = g.reshape(4, nodes.shape[0], -1)
    return (8.0 * (g[0] - g[1]) - (g[2] - g[3])) / (12.0 * h)


class Ladder:
    """The K ladder of one method. ``rung`` solves one degree; ``run`` doubles until the padded test passes."""

    def __init__(self, method, raw, inp, log):
        self.method = method
        self.raw = raw
        self.inp = inp
        self.log = log
        self.beta = inp["beta"]
        self.masses = inp["masses"]
        self.h = inp["step"]
        self.rho = inp["rho"]
        self.eta = inp["eta"]
        self.saved = {}
        self.rows = []
        self.below_eta = {}
        self.orbit = None
        self.carry = None
        self.next = None
        self.seconds = {
            "seed": 0.0,
            "gp_fit": 0.0,
            "gp_hessian": 0.0,
            "newton_linear_algebra": 0.0,
        }

    def seed(self):
        t0 = time.perf_counter()
        x_ts, masses, beta, h = self.inp["x_ts"], self.masses, self.beta, self.h
        mode, lam = imaginary_mode(self.inp["h_ts"], masses)
        values = []

        def along(amp):
            coeff = initial_coefficients(x_ts, mode, masses, beta, amp, 2)
            with purpose(self.raw, "seed"):
                _, grad, _ = self.raw(nodes_of(coeff, beta), 1)
            r, _, _, _ = project(coeff, beta, masses, grad)
            value = float(r.reshape(coeff.shape)[1] @ mode)
            values.append({"amplitude": float(amp), "along_mode": value})
            return value

        amp = h
        f = along(amp)
        bracket = None
        for _ in range(SEED_DOUBLINGS):
            nxt = 2.0 * amp
            fn = along(nxt)
            if f * fn <= 0.0:
                bracket = [amp, nxt, f]
                break
            amp, f = nxt, fn
        if bracket is None:
            raise RuntimeError(
                "the residual along the unstable mode does not change sign"
            )
        lo, hi, flo = bracket
        while hi - lo > h:
            mid = 0.5 * (lo + hi)
            fm = along(mid)
            if flo * fm <= 0.0:
                hi = mid
            else:
                lo, flo = mid, fm
        amp = 0.5 * (lo + hi)
        self.b_min = orbit_length_of(h, mode, x_ts, beta, masses)
        perm, rmsd = mode_permutation(
            x_ts, mode, self.inp["symbols"], max(amp, bond_length(x_ts))
        )
        self.coord_perm = None if perm is None else coord_perm_from_atoms(perm)
        self.coeff = initial_coefficients(x_ts, mode, masses, beta, amp, 2)
        self.seconds["seed"] = time.perf_counter() - t0
        self.seed_info = {
            "amplitude": float(amp),
            "unstable_eigenvalue": float(lam),
            "b_min": float(self.b_min),
            "permutation": None if perm is None else [int(p) for p in perm],
            "permutation_rmsd": rmsd,
            "evaluations": values,
            "seconds": self.seconds["seed"],
        }
        self.log(
            "seed "
            + json.dumps(
                {k: v for k, v in self.seed_info.items() if k != "evaluations"}
            )
        )
        if self.method == "gp":
            self.orbit = Orbit10(
                x_ts,
                self.inp["e_ts"],
                self.inp["g_ts"],
                self.inp["h_ts"],
                self.coord_perm,
                self.eta,
            )

    def first_of(self, coeff):
        """Nodes, energies and gradients of ``coeff``, the first residual of a solve."""
        nodes = nodes_of(coeff, self.beta)
        with purpose(self.raw, "residual"):
            energy, grad, _ = self.raw(nodes, 1)
        return nodes, energy, grad

    def pad(self, coeff, last):
        """``coeff`` padded with zeros to 2K, with its nodes, energies and gradients.

        Node 2i of 2K is node i of K: θ = 2iπ/(4K) = iπ/(2K) in binary floating
        point, and the modes K to 2K-1 are zero. Its gradient is the one at the
        K node. Only the odd nodes are new.
        """
        nodes, energy, grad = last
        padded = grow(coeff, 2 * coeff.shape[0])
        theta, _, _ = cc_grid(dealias_M(padded.shape[0]), self.beta)
        odd = cosine_at(padded, theta[1::2])
        with purpose(self.raw, "residual"):
            e_odd, g_odd, _ = self.raw(odd, 1)
        nodes2 = np.empty((theta.size, nodes.shape[1]))
        grad2 = np.empty_like(nodes2)
        energy2 = np.empty(theta.size)
        nodes2[0::2], nodes2[1::2] = nodes, odd
        grad2[0::2], grad2[1::2] = grad, g_odd
        energy2[0::2], energy2[1::2] = energy, e_odd
        return padded, (nodes2, energy2, grad2)

    def _solve(self, coeff, first, start, jacobian, reject, accept):
        """Newton on the true residual from ``first`` = (nodes, energy, grad) at ``coeff``.

        start(nodes, energy, grad) runs once. jacobian(coeff, nodes, grad) returns
        the Jacobian and whether it holds true Hessians at every node.
        reject(coeff, nodes, step) follows a step that is not accepted, and
        accept(nodes, grad, new_nodes, new_grad) one that is.
        """
        beta, masses, rho = self.beta, self.masses, self.rho
        nodes, energy, grad = first
        r, gmax, _, q = project(coeff, beta, masses, grad)
        out = {"start": gmax, "steps": [], "floor": False}
        start(nodes, energy, grad)
        if gmax < self.eta and coeff.shape[0] not in self.below_eta:
            self.below_eta[coeff.shape[0]] = (coeff.copy(), gmax)
        while gmax > rho:
            jac, exact = jacobian(coeff, nodes, grad)
            t0 = time.perf_counter()
            step = _bordered_step(jac, r, q, 0.0)
            self.seconds["newton_linear_algebra"] += time.perf_counter() - t0
            with purpose(self.raw, "residual"):
                got = line_search(
                    self.raw, coeff, step, gmax, beta, masses, rho, self.b_min
                )
            row = {
                "residual": gmax,
                "exact_jacobian": bool(exact),
                "tried": got["tried"],
            }
            if got["coeff"] is None:
                row["accepted"] = False
                if exact:
                    out["steps"].append(row)
                    out["floor"] = True
                    break
                row["bought"] = reject(coeff, nodes, step)
                out["steps"].append(row)
                continue
            row.update({"accepted": True, "alpha": got["alpha"], "after": got["gmax"]})
            row["update"] = accept(nodes, grad, got["nodes"], got["grad"])
            out["steps"].append(row)
            coeff, nodes, energy, grad, r, gmax, q = (
                got["coeff"],
                got["nodes"],
                got["energy"],
                got["grad"],
                got["r"],
                got["gmax"],
                got["q"],
            )
            if gmax < self.eta and coeff.shape[0] not in self.below_eta:
                self.below_eta[coeff.shape[0]] = (coeff.copy(), gmax)
        out["residual"] = gmax
        return coeff, (nodes, energy, grad), out

    def _direct(self, coeff, first):
        """Chord Newton: five-point Hessians at the first nodes, rebuilt when a step is not accepted."""
        state = {"hess": None}

        def start(nodes, energy, grad):
            pass

        def jacobian(c, nodes, grad):
            fresh = state["hess"] is None
            if fresh:
                with purpose(self.raw, "hessian"):
                    state["hess"] = fdstep.hessians(self.raw, nodes, self.h, 5)
                state["jac"] = project(c, self.beta, self.masses, grad, state["hess"])[
                    2
                ]
            return state["jac"], fresh

        def reject(c, nodes, step):
            state["hess"] = None
            return {"jacobian": "rebuilt"}

        def accept(nodes, grad, new_nodes, new_grad):
            return None

        coeff, last, out = self._solve(coeff, first, start, jacobian, reject, accept)
        out["jacobians"] = sum(1 for row in out["steps"] if row["exact_jacobian"])
        return coeff, last, out

    def _gp(self, coeff, first):
        """Quasi-Newton on per-node Hessians that start from the posterior; see the module docstring."""
        orbit, h, two_delta = self.orbit, self.h, 2.0 * self.inp["delta"]
        state = {"bought": {"hvp": 0, "hessian": 0}, "secants": 0, "below_noise": 0}

        def start(nodes, energy, grad):
            t0 = time.perf_counter()
            tol = 0.0 if orbit.x.shape[0] == 0 else resolvable_step(orbit.model)
            new, replaced = orbit.assimilate(nodes, energy, grad, tol)
            state["search"] = orbit.search_length()
            state["dedup"] = dedup = resolvable_step(orbit.model)
            self.seconds["gp_fit"] += time.perf_counter() - t0
            n = nodes.shape[0]
            b = np.empty((n, nodes.shape[1], nodes.shape[1]))
            exact = np.zeros(n, dtype=bool)
            carried = np.zeros(n, dtype=bool)
            if self.carry is not None:
                old_nodes, old_b, old_exact = self.carry
                dist = np.linalg.norm(
                    nodes[:, None, :] - old_nodes[None, :, :], axis=-1
                )
                j = np.argmin(dist, axis=1)
                carried = dist[np.arange(n), j] <= dedup
                b[carried] = old_b[j[carried]]
                exact[carried] = old_exact[j[carried]]
            t0 = time.perf_counter()
            if np.any(~carried):
                b[~carried] = orbit.h0[None, :, :] + orbit.model.predict_hessian(
                    nodes[~carried]
                )
            self.seconds["gp_hessian"] += time.perf_counter() - t0
            state.update({"b": b, "exact": exact, "hvp": np.zeros(n, dtype=bool)})
            state["assimilated"] = {
                "new": new,
                "replaced": replaced,
                "n_train": int(orbit.x.shape[0]),
                "carried": int(np.sum(carried)),
                "posterior": int(np.sum(~carried)),
            }

        def jacobian(c, nodes, grad):
            return project(c, self.beta, self.masses, grad, state["b"])[2], bool(
                np.all(state["exact"])
            )

        def reject(c, nodes, step):
            disp = displacement_at_nodes(c, step, self.beta)
            length = np.linalg.norm(disp, axis=1)
            open_ = ~state["exact"]
            full = open_ & (state["hvp"] | ~(length > 0.0))
            hvp = open_ & ~full
            b = state["b"]
            if np.any(hvp):
                v = disp[hvp] / length[hvp, None]
                with purpose(self.raw, "hvp"):
                    hv = hessian_vector(self.raw, nodes[hvp], v, h)
                for i, vi, hvi in zip(np.flatnonzero(hvp), v, hv):
                    b[i] = psb(b[i], vi, hvi)
                state["hvp"][hvp] = True
            if np.any(full):
                with purpose(self.raw, "hessian"):
                    b[full] = fdstep.hessians(self.raw, nodes[full], h, 5)
                state["exact"][full] = True
            bought = {"hvp": int(np.sum(hvp)), "hessian": int(np.sum(full))}
            for key in bought:
                state["bought"][key] += bought[key]
            return bought

        def accept(nodes, grad, new_nodes, new_grad):
            s = new_nodes - nodes
            y = new_grad - grad
            b = state["b"]
            length = np.linalg.norm(s, axis=1)
            miss = np.max(np.abs(y - np.einsum("nij,nj->ni", b, s)), axis=1)
            use = (length > 0.0) & (miss > two_delta)
            for i in np.flatnonzero(use):
                b[i] = psb(b[i], s[i] / length[i], y[i] / length[i])
            state["exact"] &= length <= state["dedup"]
            state["hvp"][:] = False
            state["secants"] += int(np.sum(use))
            state["below_noise"] += int(np.sum(~use))
            return {"secants": int(np.sum(use)), "below_noise": int(np.sum(~use))}

        coeff, last, out = self._solve(coeff, first, start, jacobian, reject, accept)
        self.carry = (last[0], state["b"], state["exact"])
        out.update(
            {
                "length_search": state["search"],
                "dedup": state["dedup"],
                "bought": state["bought"],
                "secants": state["secants"],
                "below_noise": state["below_noise"],
                "assimilated": state["assimilated"],
                "n_train": int(orbit.x.shape[0]),
            }
        )
        return coeff, last, out

    def rung(self, k):
        t0 = time.perf_counter()
        before = self.raw.misses
        split0 = dict(self.raw.by_purpose)
        fit0 = self.seconds["gp_fit"]
        hes0 = self.seconds["gp_hessian"]
        if self.next is not None and self.next[0].shape[0] == k:
            coeff, first = self.next
        else:
            coeff = grow(self.coeff, k)
            first = self.first_of(coeff)
        solve = self._direct if self.method == "direct" else self._gp
        coeff, last, out = solve(coeff, first)
        self.coeff = coeff
        self.saved[k] = coeff.copy()
        self.next = self.pad(coeff, last)
        _, gmax2, _, _ = project(self.next[0], self.beta, self.masses, self.next[1][2])
        out.update(
            {
                "K": int(k),
                "padded_residual": gmax2,
                "top": bool(gmax2 <= max(self.rho, out["residual"])),
                "b_int": float(kinetic_integrals(coeff, self.beta, self.masses)[1]),
                "gradients": int(self.raw.misses - before),
                "by_purpose": {
                    key: self.raw.by_purpose.get(key, 0) - split0.get(key, 0)
                    for key in self.raw.by_purpose
                },
                "seconds": time.perf_counter() - t0,
                "gp_fit_seconds": self.seconds["gp_fit"] - fit0,
                "gp_hessian_seconds": self.seconds["gp_hessian"] - hes0,
            }
        )
        self.rows.append(out)
        brief = {
            key: out[key]
            for key in (
                "K",
                "start",
                "residual",
                "floor",
                "padded_residual",
                "top",
                "gradients",
                "seconds",
            )
            if key in out
        }
        brief["steps"] = len(out["steps"])
        brief["by_purpose"] = out["by_purpose"]
        if self.method == "gp":
            search = out["length_search"]
            brief.update(
                {
                    "n_train": out["n_train"],
                    "assimilated": out["assimilated"],
                    "bought": out["bought"],
                    "secants": out["secants"],
                    "below_noise": out["below_noise"],
                    "length": search["length_scale"],
                    "nfev": search["nfev"],
                    "failed_factorizations": search["failed_factorizations"],
                    "fit_s": out["gp_fit_seconds"],
                    "hessian_s": out["gp_hessian_seconds"],
                }
            )
        else:
            brief["jacobians"] = out["jacobians"]
        self.log(f"{self.method} rung " + json.dumps(brief))
        return out

    def run(self):
        self.seed()
        k = 2
        while True:
            out = self.rung(k)
            if out["top"]:
                return k
            k *= 2

    def extend(self):
        k = 2 * max(self.saved)
        self.rung(k)
        return k


def stalled(values):
    """True when the last three steps of a ladder do not fall in size."""
    d = np.abs(np.diff(np.asarray(values, dtype=np.float64)))
    return bool(d.size >= 3 and d[-3] <= d[-2] <= d[-1])


def remainder(values):
    """Remainder bound of a refinement ladder; see the module docstring."""
    if len(values) < 3:
        return None
    d = np.diff(np.asarray(values, dtype=np.float64))
    out = {"stalled": stalled(values), "steps": d.tolist()}
    if d.size >= 3:
        last = d[-3:]
        same = bool(np.all(last > 0.0) or np.all(last < 0.0))
        ratios = np.abs(last[1:] / last[:-1]) if same else None
        if same and ratios[0] < 1.0 and ratios[1] < 1.0:
            r = float(np.max(ratios))
            return dict(
                out, kind="geometric", bound=float(abs(d[-1]) * r / (1.0 - r)), ratio=r
            )
    return dict(out, kind="floor", bound=float(max(abs(d[-1]), abs(d[-2]))))


def settled(rem, T):
    return rem["bound"] <= T or rem["stalled"]


def frames_at(coeff, beta, nq):
    """The fold frames τ_j = j β / nq, j ≤ nq/2, one row at a time, so a frame does not depend on nq."""
    tau = np.arange(nq // 2 + 1) * beta / nq
    return np.vstack(
        [cosine_path(coeff, beta, tau[j : j + 1])[0] for j in range(tau.size)]
    )


class Samples:
    """Five-point Hessians and energies of one orbit on doubling grids. The even frames repeat."""

    def __init__(self, raw, coeff, inp, h, saddle):
        self.raw = raw
        self.coeff = np.array(coeff, copy=True)
        self.inp = inp
        self.h = float(h)
        self.saddle = saddle
        self.grids = {}
        self.lns = {}

    def sample(self, nq):
        if nq in self.grids:
            return self.grids[nq]
        beta, masses = self.inp["beta"], self.inp["masses"]
        t0 = time.perf_counter()
        before = self.raw.misses
        uniq = frames_at(self.coeff, beta, nq)
        hs = fdstep.hessians(self.raw, uniq, self.h, 5)
        energy_u, _, _ = self.raw(uniq, 1)
        inv = 1.0 / np.sqrt(masses)
        w = _scatter_fold(inv[None, :, None] * hs * inv[None, None, :], nq)
        frames = _scatter_fold(uniq, nq)
        energy = _scatter_fold(energy_u, nq)
        out = _orbit_factors(
            self.coeff,
            beta,
            masses,
            frames,
            energy,
            self.saddle["x"],
            self.saddle["e"],
            self.saddle["h"],
        )
        out.update(
            {
                "w": w,
                "nq": int(nq),
                "seconds": time.perf_counter() - t0,
                "xtb_gradients": int(self.raw.misses - before),
            }
        )
        self.grids[nq] = out
        return out

    def ln(self, nq, modes):
        key = (int(nq), int(modes))
        if key not in self.lns:
            row = ln_kappa(self.sample(nq), self.inp["beta"], modes)
            self.lns[key] = row
        return self.lns[key]["ln"]


def section_and_grid(top, T, log):
    """The smallest section M and grid nq whose remainders are both at most T."""
    modes, nq = 8, 32
    while True:
        sec_lns = [top.ln(nq, 2**j) for j in range(1, int(math.log2(modes)) + 1)]
        sec = remainder(sec_lns)
        log(
            "section "
            + json.dumps({"nq": nq, "M": modes, "lns": sec_lns, "remainder": sec})
        )
        if not settled(sec, T):
            modes *= 2
            nq = max(nq, 4 * modes)
            continue
        grids = [4 * modes * 2**j for j in range(int(math.log2(nq // (4 * modes))) + 1)]
        if len(grids) < 3:
            nq *= 2
            continue
        grid_lns = [top.ln(q, modes) for q in grids]
        grid = remainder(grid_lns)
        log(
            "grid "
            + json.dumps({"M": modes, "nq": grids, "lns": grid_lns, "remainder": grid})
        )
        if not settled(grid, T):
            nq *= 2
            continue
        return modes, nq, sec, grid


def certify(ladder, samples_of, T, log, samples=None):
    """Section, grid and path ladders of the top orbit, each to a remainder of at most T.

    ``samples`` maps K to its Samples and carries them from one call to the next.
    """
    samples = {} if samples is None else samples

    def at(k):
        if k not in samples:
            samples[k] = samples_of(ladder.saved[k])
        return samples[k]

    while True:
        k_top = max(ladder.saved)
        modes, nq, sec, grid = section_and_grid(at(k_top), T, log)
        ks = [
            k for k in (k_top // 8, k_top // 4, k_top // 2, k_top) if k in ladder.saved
        ]
        path_lns = [at(k).ln(nq, modes) for k in ks]
        path = remainder(path_lns)
        log(
            "path "
            + json.dumps(
                {"K": ks, "nq": nq, "M": modes, "lns": path_lns, "remainder": path}
            )
        )
        if path is not None and settled(path, T):
            break
        ladder.extend()
    row = at(k_top).lns[(nq, modes)]
    return {
        "T": float(T),
        "K": int(k_top),
        "nq": int(nq),
        "modes": int(modes),
        "ln": row["ln"],
        "kappa": row["kappa"],
        "section": sec,
        "grid": grid,
        "path": path,
        "path_K": ks,
        "path_lns": path_lns,
        "terms": {
            "section": sec["bound"],
            "grid": grid["bound"],
            "path": path["bound"],
        },
        "row": dict(row),
        "samples": {
            int(k): {
                int(q): {"seconds": s["seconds"], "xtb_gradients": s["xtb_gradients"]}
                for q, s in at(k).grids.items()
            }
            for k in ks
        },
        "table": {f"{q},{m}": v["ln"] for (q, m), v in at(k_top).lns.items()},
    }


def saddle_of(inp, h_ts=None, x=None, e=None):
    return {
        "x": inp["x_ts"] if x is None else x,
        "e": inp["e_ts"] if e is None else e,
        "h": inp["h_ts"] if h_ts is None else h_ts,
    }


def search(method, raw, inp, log):
    ladder = Ladder(method, raw, inp, log)
    t0 = time.perf_counter()
    k_top = ladder.run()
    seconds = time.perf_counter() - t0
    return ladder, {
        "method": method,
        "K_top": int(k_top),
        "seconds": seconds,
        "rows": ladder.rows,
        "seed": ladder.seed_info,
        "calls": raw.counts(),
        "breakdown": dict(ladder.seconds),
        "rho": inp["rho"],
    }


def save_search(path, ladder, summary):
    arrays.save(
        path + "-orbits.json",
        {
            **{f"k{k}": c for k, c in ladder.saved.items()},
            **{f"below_eta_k{k}": c for k, (c, _g) in ladder.below_eta.items()},
        },
    )
    summary = dict(summary)
    summary["below_eta"] = {int(k): g for k, (_c, g) in ladder.below_eta.items()}
    with open(path + ".json", "w") as handle:
        json.dump(summary, handle, indent=1)
        handle.write("\n")


def newton_probe(raw, coeff, inp):
    """The orbit after one Newton step with true Hessians, taken without a test."""
    beta, masses = inp["beta"], inp["masses"]
    nodes = nodes_of(coeff, beta)
    _, grad, _ = raw(nodes, 1)
    hess = fdstep.hessians(raw, nodes, inp["step"], 5)
    r, gmax, jac, q = project(coeff, beta, masses, grad, hess)
    step = _bordered_step(jac, r, q, 0.0)
    trial = coeff + step.reshape(coeff.shape)
    _, g_t, _ = raw(nodes_of(trial, beta), 1)
    return trial, {
        "residual_before": gmax,
        "residual_after": project(trial, beta, masses, g_t)[1],
        "step_max": float(np.max(np.abs(step))),
    }


def probes(inp, gp_ladder, direct_ladder, cert, pool, log):
    masses, h = inp["masses"], inp["step"]
    nq, modes = cert["nq"], cert["modes"]
    coeff = gp_ladder.saved[cert["K"]]
    run_ln = cert["ln"]
    out = {}
    d = masses.size

    t0 = time.perf_counter()
    raw = ExactCache(pool.raw, d)
    rows = []
    for factor in STEP_PROBES:
        hp = factor * h
        h_ts = fdstep.hessians(raw, inp["x_ts"][None, :], hp, 5)[0]
        ln = Samples(raw, coeff, inp, hp, saddle_of(inp, h_ts=h_ts)).ln(nq, modes)
        rows.append({"factor": factor, "step": hp, "ln": ln, "minus_run": ln - run_ln})
        log("probe step " + json.dumps(rows[-1]))
    out["step"] = {
        "rows": rows,
        "term": max(abs(r["minus_run"]) for r in rows),
        "gradients": raw.misses,
        "seconds": time.perf_counter() - t0,
    }

    t0 = time.perf_counter()
    raw = ExactCache(pool.raw, d)
    trial, info = newton_probe(raw, coeff, inp)
    ln = Samples(raw, trial, inp, h, saddle_of(inp)).ln(nq, modes)
    info.update({"ln": ln, "minus_run": ln - run_ln})
    out["orbit"] = dict(
        info,
        term=abs(ln - run_ln),
        gradients=raw.misses,
        seconds=time.perf_counter() - t0,
    )
    log("probe orbit " + json.dumps(info))

    t0 = time.perf_counter()
    raw = ExactCache(pool.raw, d)
    k_top = cert["K"]
    extended = []
    while max(direct_ladder.saved) < k_top:
        extended.append(direct_ladder.extend())
    ln_direct = Samples(raw, direct_ladder.saved[k_top], inp, h, saddle_of(inp)).ln(
        nq, modes
    )
    out["direct_gap"] = {
        "ln": ln_direct,
        "minus_run": ln_direct - run_ln,
        "K": int(k_top),
        "extended": extended,
        "gradients": raw.misses,
        "seconds": time.perf_counter() - t0,
    }
    log("probe direct " + json.dumps(out["direct_gap"]))

    if k_top in gp_ladder.below_eta:
        t0 = time.perf_counter()
        raw = ExactCache(pool.raw, d)
        c_eta, g_eta = gp_ladder.below_eta[k_top]
        ln_eta = Samples(raw, c_eta, inp, h, saddle_of(inp)).ln(nq, modes)
        out["first_below_eta"] = {
            "ln": ln_eta,
            "minus_run": ln_eta - run_ln,
            "residual": g_eta,
            "gradients": raw.misses,
            "seconds": time.perf_counter() - t0,
        }
        log("probe below_eta " + json.dumps(out["first_below_eta"]))

    t0 = time.perf_counter()
    rows = []
    calls = 0
    for factor in SCC_PROBES:
        acc = factor * inp["accuracy"]
        probe_pool = GFN2Pool(inp["symbols"], accuracy=acc)
        raw = ExactCache(probe_pool.raw, d)
        x_a, e_a, _g_a, h_a, saddle_hist = refine_saddle(raw, inp["x_ts"], masses, h)
        sub = dict(inp)
        sub.update({"x_ts": x_a, "e_ts": e_a, "h_ts": h_a})
        ladder = Ladder("direct", raw, sub, log)
        ladder.b_min = gp_ladder.b_min
        ladder.coeff = coeff.copy()
        c_a, _last, newton = ladder._direct(coeff.copy(), ladder.first_of(coeff))
        ln = Samples(raw, c_a, sub, h, saddle_of(sub)).ln(nq, modes)
        calls += raw.misses
        probe_pool.close()
        rows.append(
            {
                "factor": factor,
                "accuracy": acc,
                "ln": ln,
                "minus_run": ln - run_ln,
                "saddle_energy_minus_run": e_a - inp["e_ts"],
                "orbit_shift_max": float(np.max(np.abs(c_a - coeff))),
                "residual": newton["residual"],
                "floor": newton["floor"],
                "newton_steps": len(newton["steps"]),
                "saddle_newton": saddle_hist,
            }
        )
        log(
            "probe scc "
            + json.dumps({k: v for k, v in rows[-1].items() if k != "saddle_newton"})
        )
    out["scc"] = {
        "rows": rows,
        "term": max(abs(r["minus_run"]) for r in rows),
        "gradients": calls,
        "seconds": time.perf_counter() - t0,
    }
    return out


def digits(value, bound):
    """Decimal place of the last digit of ``value`` that ``bound`` leaves intact."""
    return int(math.floor(math.log10(abs(value) * bound))) + 1


def budget(inp, cert, probe):
    terms = dict(cert["terms"])
    terms.update(
        {
            "step": probe["step"]["term"],
            "scc": probe["scc"]["term"],
            "orbit": max(probe["orbit"]["term"], abs(probe["direct_gap"]["minus_run"])),
        }
    )
    total = float(sum(terms[name] for name in BUDGET_TERMS))
    bar = inp["bar"]
    diff = cert["ln"] - inp["reference_ln"]
    place = digits(math.exp(cert["ln"]), total)
    return {
        "terms": terms,
        "U": total,
        "T": cert["T"],
        "B": bar,
        "probe_terms": float(sum(terms[name] for name in PROBE_TERMS)),
        "ln": cert["ln"],
        "reference_ln": inp["reference_ln"],
        "minus_reference": diff,
        "within_bar": bool(total <= bar),
        "agrees": bool(abs(diff) <= total + bar),
        "pass": bool(total <= bar and abs(diff) <= total + bar),
        "run8_bar": RUN8_BAR,
        "within_run8_bar": bool(total <= RUN8_BAR),
        "kappa": math.exp(cert["ln"]),
        "kappa_rounded": round(math.exp(cert["ln"]), -place),
        "last_place": -place,
    }


def make_raw(inp, serial, accuracy=None):
    acc = inp["accuracy"] if accuracy is None else accuracy
    if serial:
        return GFN2(inp["symbols"], accuracy=acc), None
    pool = GFN2Pool(inp["symbols"], accuracy=acc)
    return pool, pool


def cmd_search(args):
    inp = load()
    record = provenance.record()
    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, f"search-{args.method}.txt"))
    engine, pool = make_raw(inp, args.serial)
    raw = ExactCache(engine.raw, inp["masses"].size)
    t0 = time.perf_counter()
    ladder, summary = search(args.method, raw, inp, log)
    summary["process_seconds"] = time.perf_counter() - t0
    summary["serial"] = bool(args.serial)
    record["finished"] = provenance.now()
    summary["provenance"] = record
    save_search(os.path.join(args.out, f"search-{args.method}"), ladder, summary)
    if pool is not None:
        pool.close()
    log(
        "done "
        + json.dumps(
            {
                "method": args.method,
                "K_top": summary["K_top"],
                "seconds": summary["seconds"],
                "gradients": summary["calls"]["misses"],
            }
        )
    )


def cmd_main(args):
    inp = load()
    record = provenance.record()
    os.makedirs(LOGS, exist_ok=True)
    log = Log(os.path.join(LOGS, "run.txt"))
    log(
        "inputs "
        + json.dumps(
            {
                "beta": inp["beta"],
                "step": inp["step"],
                "accuracy": inp["accuracy"],
                "eta": inp["eta"],
                "delta": inp["delta"],
                "rho": inp["rho"],
                "bar": inp["bar"],
                "reference_ln": inp["reference_ln"],
                "T": inp["bar"] / len(BUDGET_TERMS),
            }
        )
    )
    pool = GFN2Pool(inp["symbols"], accuracy=inp["accuracy"])
    d = inp["masses"].size
    summary = {"provenance": record}

    ladders = {}
    for method in ("direct", "gp"):
        raw = ExactCache(pool.raw, d)
        ladder, found = search(method, raw, inp, log)
        found["cache_check"] = raw.verify(
            nodes_of(ladder.saved[found["K_top"]], inp["beta"])
        )
        save_search(os.path.join(LOGS, f"search-{method}"), ladder, found)
        ladders[method] = ladder
        summary[f"search_{method}"] = {k: v for k, v in found.items() if k != "rows"}

    bar = inp["bar"]
    rates = {}
    for method in ("gp", "direct"):
        raw = ExactCache(pool.raw, d)
        ladders[method].raw = raw
        rates[method] = {"raw": raw, "samples": {}, "seconds": 0.0}

    def rate(method, T):
        state = rates[method]
        raw = state["raw"]
        t0 = time.perf_counter()

        def samples_of(coeff):
            return Samples(raw, coeff, inp, inp["step"], saddle_of(inp))

        cert = certify(ladders[method], samples_of, T, log, state["samples"])
        state["seconds"] += time.perf_counter() - t0
        cert.update(
            {
                "gradients": raw.misses,
                "cache": raw.counts(),
                "seconds": state["seconds"],
            }
        )
        log(
            f"rate {method} "
            + json.dumps(
                {
                    k: cert[k]
                    for k in (
                        "T",
                        "K",
                        "nq",
                        "modes",
                        "ln",
                        "kappa",
                        "terms",
                        "gradients",
                        "seconds",
                    )
                }
            )
        )
        return cert

    rounds = []
    T = bar / len(BUDGET_TERMS)
    while True:
        cert = rate("gp", T)
        probe = probes(inp, ladders["gp"], ladders["direct"], cert, pool, log)
        result = budget(inp, cert, probe)
        rounds.append({"T": T, "certificate": cert, "probes": probe, "budget": result})
        log("budget " + json.dumps(result))
        if len(rounds) > 1 or result["U"] <= bar or result["probe_terms"] >= bar:
            break
        T = min(T, (bar - result["probe_terms"]) / len(LADDER_TERMS))
    certs = {"gp": cert, "direct": rate("direct", T)}
    for method, state in rates.items():
        top = certs[method]
        top["cache_check"] = state["raw"].verify(
            frames_at(ladders[method].saved[top["K"]], inp["beta"], top["nq"])
        )
        arrays.save(
            os.path.join(LOGS, f"orbits-{method}.json"),
            {f"k{k}": c for k, c in ladders[method].saved.items()},
        )
    summary.update({"rate": certs, "rounds": rounds, "probes": probe, "budget": result})
    pool.close()
    record["finished"] = provenance.now()
    with open(os.path.join(LOGS, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=1, default=float)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="one search, for the timing runs")
    s.add_argument("--method", choices=("direct", "gp"), required=True)
    s.add_argument(
        "--serial", action="store_true", help="tblite in this process, one thread"
    )
    s.add_argument("--out", required=True)
    sub.add_parser("main", help="both searches, both rates, the probes and the budget")
    args = parser.parse_args()
    if args.cmd == "search":
        cmd_search(args)
    else:
        cmd_main(args)


if __name__ == "__main__":
    main()
