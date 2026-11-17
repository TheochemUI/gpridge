#!/usr/bin/env python3
"""Run 10 shifts. ln κ from run 8 to run 10 one setting at a time, and the orbit tests.

Chain. Each row changes one setting of the row above and evaluates ln κ
again, so the differences of consecutive rows add up to the change
between the end rows. The settings of runs 8 and 9 are read from their
drivers and logs: the SCC accuracy from run8_case and run9_case, the
steps from the setup lines of bench/instanton_gp/runs/run8/logs/run.txt and run9/logs/run.txt,
and the orbit, nq and M from their certificates and paths.json.

  A  run 8 as logged: the run 8 orbit, SCC accuracy 0.01, the saddle of
     data/malo_saddle_x.txt and malo_saddle_e.txt with its Hessian by
     central difference at the provisional step h0, orbit Hessians by
     central difference at the run 8 step h8, nq = 1792, M = 56
  B  the saddle Hessian at h8
  C  both Hessians at the run 9 step h9
  D  SCC accuracy 0.001
  E  the run 9 orbit
  F  nq = 3584, run 9 as logged
  G  both Hessians by central difference at h*
  H  both by the five-point difference at h*
  I  SCC accuracy a = η
  J  the saddle refined at a = η, with its energy and Hessian
     (bench/instanton_gp/runs/run10/logs/inputs-arrays.json)
  K  the run 10 surrogate orbit
  L  the certified nq and M of run 10, run 10 as logged

Rows A to K follow run9_case.sample_orbit with the stencil as an
argument, and row L is run10_case.Samples. Rows A, F and L are compared
with the logged ln κ of their runs. Each row also records the parts of
ln κ = Hill raw + phase + log_rot + log_2sinh - action, so a difference
is traced to the part that moved.

Orbit tests. Run 9 stopped both searches once the residual was under
η. Run 10 runs Newton to ρ.

  run 9   one Newton step with true central-difference Hessians on the
          run 9 orbit, rated at the settings of row F
  run 10  for each method, the first orbit of the highest rung whose
          residual fell below η during Newton, against the final orbit
          of that rung, both at the certified nq and M of run 10

Reproduction, from the repository root, after run10_case.py main:

    python3 bench/instanton_gp/run10_shift.py
"""

from __future__ import annotations

import json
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
sys.path.insert(0, HERE)

import arrays  # noqa: E402
import run10_case as rc  # noqa: E402
import provenance  # noqa: E402
import run8_case  # noqa: E402
import run9_case  # noqa: E402
from gpr_optim.instanton.spectral.cc_galerkin import _bordered_step  # noqa: E402
from gpr_optim.instanton import fdstep  # noqa: E402
from gpr_optim.instanton.gfn2 import GFN2Pool  # noqa: E402
from gpr_optim.instanton.solve import TruePotential  # noqa: E402
from run9_case import _orbit_factors, ln_kappa  # noqa: E402
from gpr_optim.instanton.spectral.spectral import CallCounter, fluctuation_samples  # noqa: E402

OUT = os.path.join(rc.LOGS, "shift")
RUNS = os.path.join(HERE, "runs")
DATA = os.path.join(HERE, "data")
PARTS = ("hill_raw", "phase", "log_rot", "log_2sinh", "action")


def setup_line(run):
    with open(os.path.join(RUNS, run, "logs", "run.txt")) as handle:
        for line in handle:
            if line.startswith("setup "):
                return json.loads(line[len("setup ") :])
    raise RuntimeError(f"{run}/logs/run.txt has no setup line")


def logged(run):
    """The certificate of a run and the orbit it rated."""
    with open(os.path.join(RUNS, run, "logs", "summary.json")) as handle:
        cert = json.load(handle)["certificate"]
    with open(os.path.join(RUNS, run, "logs", "paths.json")) as handle:
        paths = json.load(handle)
    return cert, np.asarray(paths[f"k{cert['path_K']}"])


def run9_gp_gap():
    """The surrogate minus the direct ln κ that run9/logs/run.txt records."""
    cert, _ = logged("run9")
    with open(os.path.join(RUNS, "run9", "logs", "run.txt")) as handle:
        for line in handle:
            if line.startswith("gp_rate "):
                return json.loads(line[len("gp_rate ") :])["ln"] - cert["ln"]
    raise RuntimeError("run9/logs/run.txt has no gp_rate line")


class Engine:
    """One GFN2Pool and its cache at a time, at the accuracy last asked for."""

    def __init__(self, symbols, d):
        self.symbols = symbols
        self.d = int(d)
        self.accuracy = None
        self.pool = None
        self.raw = None
        self.spent = {}

    def at(self, accuracy):
        if accuracy != self.accuracy:
            self.close()
            self.pool = GFN2Pool(self.symbols, accuracy=accuracy)
            self.raw = rc.ExactCache(self.pool.raw, self.d)
            self.accuracy = accuracy
        return self.raw

    def close(self):
        if self.pool is not None:
            self.spent[str(self.accuracy)] = self.raw.counts()
            self.pool.close()
            self.pool = None


def rate9(raw, coeff, inp, step, stencil, nq, modes, saddle):
    """ln κ of run9_case.sample_orbit and ln_kappa, with the stencil as an argument."""
    beta, masses = inp["beta"], inp["masses"]
    t0 = time.perf_counter()
    before = raw.misses
    bare = TruePotential(raw, step=step, stencil=stencil)
    w, frames = fluctuation_samples(coeff, beta, masses, bare.pes, CallCounter(), nq)
    energy, _, _ = raw(frames, 0)
    sample = _orbit_factors(
        coeff, beta, masses, frames, energy, saddle["x"], saddle["e"], saddle["h"]
    )
    sample.update({"w": w, "nq": int(nq)})
    row = ln_kappa(sample, beta, modes)
    row.update({"gradients": raw.misses - before, "seconds": time.perf_counter() - t0})
    return row


def rate10(raw, coeff, inp, nq, modes):
    """ln κ of run10_case.Samples at the run 10 step and saddle."""
    t0 = time.perf_counter()
    before = raw.misses
    samples = rc.Samples(raw, coeff, inp, inp["step"], rc.saddle_of(inp))
    samples.ln(nq, modes)
    row = dict(samples.lns[(int(nq), int(modes))])
    row.update({"gradients": raw.misses - before, "seconds": time.perf_counter() - t0})
    return row


def file_saddle(raw, x, e, step, stencil):
    return {"x": x, "e": e, "h": fdstep.hessians(raw, x[None, :], step, stencil)[0]}


def newton_once(raw, coeff, inp, step, stencil):
    """One Newton step with true Hessians, taken without a test, and the residual on each side."""
    beta, masses = inp["beta"], inp["masses"]
    nodes = rc.nodes_of(coeff, beta)
    _, grad, _ = raw(nodes, 1)
    hess = fdstep.hessians(raw, nodes, step, stencil)
    r, gmax, jac, q = rc.project(coeff, beta, masses, grad, hess)
    move = _bordered_step(jac, r, q, 0.0)
    trial = coeff + move.reshape(coeff.shape)
    _, g_t, _ = raw(rc.nodes_of(trial, beta), 1)
    after = rc.project(trial, beta, masses, g_t)[1]
    return trial, {
        "residual_before": gmax,
        "residual_after": after,
        "step_max": float(np.max(np.abs(move))),
    }


def eta_stop(method, cert, raw, inp, log):
    """First orbit under η against the final orbit, at the highest rung that crossed η in Newton."""
    with open(os.path.join(rc.LOGS, f"search-{method}.json")) as handle:
        found = json.load(handle)
    z = arrays.load(os.path.join(rc.LOGS, f"search-{method}-orbits.json"))
    start = {int(row["K"]): row["start"] for row in found["rows"]}
    below = {int(k): float(g) for k, g in found["below_eta"].items()}
    crossed = [k for k in below if start[k] >= inp["eta"]]
    if not crossed:
        return None
    k = max(crossed)
    nq, modes = cert["nq"], cert["modes"]
    first = rate10(raw, z[f"below_eta_k{k}"], inp, nq, modes)
    if k in cert["path_K"]:
        final_ln = cert["path_lns"][cert["path_K"].index(k)]
        final_from = "certificate"
    else:
        final_ln = rate10(raw, z[f"k{k}"], inp, nq, modes)["ln"]
        final_from = "computed"
    out = {
        "method": method,
        "K": int(k),
        "start_residual": float(start[k]),
        "first_residual": below[k],
        "final_residual": float(
            next(row["residual"] for row in found["rows"] if row["K"] == k)
        ),
        "first_ln": first["ln"],
        "final_ln": final_ln,
        "final_from": final_from,
        "first_minus_final": first["ln"] - final_ln,
        "gradients": first["gradients"],
        "seconds": first["seconds"],
    }
    log("eta_stop " + json.dumps(out))
    return out


def main():
    inp = rc.load()
    record = provenance.record()
    os.makedirs(OUT, exist_ok=True)
    log = rc.Log(os.path.join(OUT, "shift.txt"))
    with open(os.path.join(rc.LOGS, "summary.json")) as handle:
        run10 = json.load(handle)
    cert10 = run10["rate"]["gp"]
    orbits10 = arrays.load(os.path.join(rc.LOGS, "orbits-gp.json"))
    orbit10 = orbits10[f"k{cert10['K']}"]
    s8, s9 = setup_line("run8"), setup_line("run9")
    cert8, orbit8 = logged("run8")
    cert9, orbit9 = logged("run9")
    x_file = np.loadtxt(os.path.join(DATA, "malo_saddle_x.txt")).reshape(-1)
    e_file = float(np.loadtxt(os.path.join(DATA, "malo_saddle_e.txt")))
    h0, h8, h9, hstar = s8["step0"], s8["step"], s9["step"], inp["step"]
    acc8, acc9, acc10 = (
        run8_case.SCC_ACCURACY,
        run9_case.SCC_ACCURACY,
        inp["accuracy"],
    )
    log(
        "settings "
        + json.dumps(
            {
                "h0": h0,
                "h8": h8,
                "h9": h9,
                "h_star": hstar,
                "accuracy": [acc8, acc9, acc10],
                "run8": {k: cert8[k] for k in ("path_K", "nq", "modes", "ln")},
                "run9": {k: cert9[k] for k in ("path_K", "nq", "modes", "ln")},
                "run10": {k: cert10[k] for k in ("K", "nq", "modes", "ln")},
                "saddle_shift_max": float(np.max(np.abs(inp["x_ts"] - x_file))),
                "saddle_energy_minus_file": inp["e_ts"] - e_file,
            }
        )
    )
    engine = Engine(inp["symbols"], inp["masses"].size)
    rows = []

    def add(label, change, row, logged_ln=None):
        row = {key: value for key, value in row.items() if key != "det_seconds"}
        row.update({"label": label, "change": change})
        if rows:
            row["minus_previous"] = row["ln"] - rows[-1]["ln"]
            row["parts_minus_previous"] = {
                part: row[part] - rows[-1][part] for part in PARTS
            }
        if logged_ln is not None:
            row["logged_ln"] = logged_ln
            row["minus_logged"] = row["ln"] - logged_ln
        rows.append(row)
        log("row " + json.dumps(row))

    nq8, m8 = cert8["nq"], cert8["modes"]
    nq9, m9 = cert9["nq"], cert9["modes"]
    raw = engine.at(acc8)
    add(
        "A",
        "run 8 as logged",
        rate9(
            raw, orbit8, inp, h8, 3, nq8, m8, file_saddle(raw, x_file, e_file, h0, 3)
        ),
        cert8["ln"],
    )
    add(
        "B",
        "saddle Hessian at h8",
        rate9(
            raw, orbit8, inp, h8, 3, nq8, m8, file_saddle(raw, x_file, e_file, h8, 3)
        ),
    )
    add(
        "C",
        "both Hessians at h9",
        rate9(
            raw, orbit8, inp, h9, 3, nq8, m8, file_saddle(raw, x_file, e_file, h9, 3)
        ),
    )
    raw = engine.at(acc9)
    saddle9 = file_saddle(raw, x_file, e_file, h9, 3)
    add("D", "SCC accuracy of run 9", rate9(raw, orbit8, inp, h9, 3, nq8, m8, saddle9))
    add("E", "run 9 orbit", rate9(raw, orbit9, inp, h9, 3, nq8, m8, saddle9))
    add(
        "F",
        "run 9 grid, run 9 as logged",
        rate9(raw, orbit9, inp, h9, 3, nq9, m9, saddle9),
        cert9["ln"],
    )
    trial9, newton9 = newton_once(raw, orbit9, inp, h9, 3)
    moved = rate9(raw, trial9, inp, h9, 3, nq9, m9, saddle9)
    newton9.update(
        {
            "ln": moved["ln"],
            "minus_row_F": moved["ln"] - rows[-1]["ln"],
            "run9_gp_minus_direct": run9_gp_gap(),
            "eta": run9_case.ETA,
        }
    )
    log("newton9 " + json.dumps(newton9))
    add(
        "G",
        "central difference at h*",
        rate9(
            raw,
            orbit9,
            inp,
            hstar,
            3,
            nq9,
            m9,
            file_saddle(raw, x_file, e_file, hstar, 3),
        ),
    )
    add(
        "H",
        "five-point difference at h*",
        rate9(
            raw,
            orbit9,
            inp,
            hstar,
            5,
            nq9,
            m9,
            file_saddle(raw, x_file, e_file, hstar, 5),
        ),
    )
    raw = engine.at(acc10)
    add(
        "I",
        "SCC accuracy a = eta",
        rate9(
            raw,
            orbit9,
            inp,
            hstar,
            5,
            nq9,
            m9,
            file_saddle(raw, x_file, e_file, hstar, 5),
        ),
    )
    add(
        "J",
        "saddle refined at a = eta",
        rate9(raw, orbit9, inp, hstar, 5, nq9, m9, rc.saddle_of(inp)),
    )
    add(
        "K",
        "run 10 surrogate orbit",
        rate9(raw, orbit10, inp, hstar, 5, nq9, m9, rc.saddle_of(inp)),
    )
    add(
        "L",
        "run 10 grid, run 10 as logged",
        rate10(raw, orbit10, inp, cert10["nq"], cert10["modes"]),
        cert10["ln"],
    )
    stops = [
        eta_stop(method, run10["rate"][method], raw, inp, log)
        for method in ("gp", "direct")
    ]
    engine.close()
    record["finished"] = provenance.now()
    out = {
        "provenance": record,
        "settings": {
            "h0": h0,
            "h8": h8,
            "h9": h9,
            "h_star": hstar,
            "accuracy": {"run8": acc8, "run9": acc9, "run10": acc10},
        },
        "rows": rows,
        "run8_to_run9": rows[5]["ln"] - rows[0]["ln"],
        "run9_to_run10": rows[-1]["ln"] - rows[5]["ln"],
        "newton9": newton9,
        "eta_stop": stops,
        "gradients": engine.spent,
    }
    with open(os.path.join(OUT, "shift.json"), "w") as handle:
        json.dump(out, handle, indent=1, default=float)
        handle.write("\n")


if __name__ == "__main__":
    main()
