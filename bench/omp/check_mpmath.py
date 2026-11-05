#!/usr/bin/env python3
"""mpmath checks for the OpenBLAS dot and for train predictions."""
import sys
from pathlib import Path

from mpmath import mp

mp.dps = 80


def lj_gradient(q, epsilon, sigma):
    dx = mp.mpf(q[3]) - mp.mpf(q[0])
    dy = mp.mpf(q[4]) - mp.mpf(q[1])
    dz = mp.mpf(q[5]) - mp.mpf(q[2])
    r2 = dx * dx + dy * dy + dz * dz
    sr2 = (mp.mpf(sigma) ** 2) / r2
    sr6 = sr2 ** 3
    sr12 = sr6 ** 2
    scale = (mp.mpf(24) * mp.mpf(epsilon) / r2) * (2 * sr12 - sr6)
    g = [mp.mpf(0)] * 6
    delta = [dx, dy, dz]
    for d in range(3):
        g[d] += scale * delta[d]
        g[3 + d] -= scale * delta[d]
    return g


def dot_check():
    n = 32
    left = [mp.mpf("0.1") * ((i * 3) % 7) for i in range(n)]
    right = [mp.mpf("0.01") * ((i * 5) % 9 + 1) for i in range(n)]
    ref = mp.fsum(a * b for a, b in zip(left, right))
    return ref


def main():
    cert_path = Path(sys.argv[1])
    log_path = Path(sys.argv[2])
    cert = cert_path.read_text().split()
    native = mp.mpf(cert[cert.index("ddot") + 1])
    ref = dot_check()
    dot_err = abs(native - ref)
    print(f"mpmath_dps 80 ddot_abs_err {dot_err}")
    bar = mp.mpf("0.0514221")
    rows_in = []
    for line in log_path.read_text().splitlines():
        if "pred_e" not in line or not line.startswith("rep "):
            continue
        toks = line.split()
        kind = toks[3]
        n = int(toks[toks.index("n") + 1])
        energy = mp.mpf(toks[toks.index("pred_e") + 1])
        g0 = toks.index("g") + 1
        grad = [mp.mpf(toks[g0 + i]) for i in range(6)]
        query = None
        if "q" in toks:
            q0 = toks.index("q") + 1
            query = [toks[q0 + i] for i in range(6)]
        rows_in.append((kind, n, energy, grad, query))
    base = {}
    for kind, n, energy, grad, _query in rows_in:
        if kind == "base" and n not in base:
            base[n] = (energy, grad)
    worst_force = mp.mpf(0)
    worst_pred = mp.mpf(0)
    rows = 0
    for kind, n, energy, grad, query in rows_in:
        if kind == "base" or query is None or n not in base:
            continue
        oracle = lj_gradient(query, "0.05", "2.5")
        for left, right in zip(grad, oracle):
            worst_force = max(worst_force, abs(left - right))
        ref_e, ref_g = base[n]
        gap = abs(energy - ref_e)
        for left, right in zip(grad, ref_g):
            gap = max(gap, abs(left - right))
        worst_pred = max(worst_pred, gap)
        rows += 1
    print(f"prediction_rows {rows}")
    print(f"pred_gap_abs {worst_pred}")
    print(f"force_gap_abs {worst_force}")
    print(f"force_bar {bar}")
    ok = dot_err < mp.mpf("1e-15") and worst_force < bar and worst_pred < mp.mpf("1e-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
