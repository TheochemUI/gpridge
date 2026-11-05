#!/usr/bin/env python3
"""High-precision checks for the OpenBLAS dot, dsyevr, and a small GP."""
import math
import sys
from pathlib import Path

from mpmath import mp

mp.dps = 80


def spd(n):
    a = mp.matrix(n)
    for j in range(n):
        for i in range(j + 1):
            v = mp.mpf("0.02") * ((i + j) % 5)
            a[i, j] = v
            a[j, i] = v
        a[j, j] += 2
    return a


def jacobi_eigenvalues(a):
    n = a.rows
    v = mp.matrix(n)
    for i in range(n):
        v[i, i] = 1
    mat = mp.matrix(a)
    for _ in range(80):
        p, q = 0, 1
        best = mp.fabs(mat[0, 1])
        for i in range(n):
            for j in range(i + 1, n):
                if mp.fabs(mat[i, j]) > best:
                    best = mp.fabs(mat[i, j])
                    p, q = i, j
        if best < mp.mpf("1e-40"):
            break
        if mat[p, p] == mat[q, q]:
            angle = mp.pi / 4
        else:
            angle = mp.mpf("0.5") * mp.atan2(
                2 * mat[p, q], mat[q, q] - mat[p, p]
            )
        c, s = mp.cos(angle), mp.sin(angle)
        for k in range(n):
            if k == p or k == q:
                continue
            aik, ajk = mat[k, p], mat[k, q]
            mat[k, p] = mat[p, k] = c * aik - s * ajk
            mat[k, q] = mat[q, k] = s * aik + c * ajk
        app, aqq, apq = mat[p, p], mat[q, q], mat[p, q]
        mat[p, p] = c * c * app - 2 * s * c * apq + s * s * aqq
        mat[q, q] = s * s * app + 2 * s * c * apq + c * c * aqq
        mat[p, q] = mat[q, p] = 0
    return sorted(mat[i, i] for i in range(n))


def gp_predict():
    xs = [mp.mpf(x) for x in ("0.0", "0.4", "0.9", "1.3")]
    ys = [mp.mpf(y) for y in ("0.2", "0.5", "0.1", "0.8")]
    query = mp.mpf("0.7")
    k = mp.matrix(4)
    for i in range(4):
        for j in range(4):
            d = xs[i] - xs[j]
            k[i, j] = mp.exp(mp.mpf("-0.5") * d * d)
        k[i, i] += mp.mpf("1e-8")
    alpha = mp.lu_solve(k, mp.matrix(ys))
    acc = mp.mpf(0)
    for i in range(4):
        d = xs[i] - query
        acc += mp.exp(mp.mpf("-0.5") * d * d) * alpha[i]
    return acc


def dot_ref():
    n = 32
    left = [mp.mpf("0.1") * ((i * 3) % 7) for i in range(n)]
    right = [mp.mpf("0.01") * ((i * 5) % 9 + 1) for i in range(n)]
    return mp.fsum(a * b for a, b in zip(left, right))


def lj_gradient(q):
    dx = mp.mpf(q[3]) - mp.mpf(q[0])
    dy = mp.mpf(q[4]) - mp.mpf(q[1])
    dz = mp.mpf(q[5]) - mp.mpf(q[2])
    r2 = dx * dx + dy * dy + dz * dz
    sr2 = (mp.mpf("2.5") ** 2) / r2
    sr6 = sr2 ** 3
    sr12 = sr6 ** 2
    scale = (mp.mpf(24) * mp.mpf("0.05") / r2) * (2 * sr12 - sr6)
    g = [mp.mpf(0)] * 6
    delta = [dx, dy, dz]
    for d in range(3):
        g[d] += scale * delta[d]
        g[3 + d] -= scale * delta[d]
    return g


def main():
    cert_text = Path(sys.argv[1]).read_text().split()
    log_text = Path(sys.argv[2]).read_text().splitlines()
    native_dot = mp.mpf(cert_text[cert_text.index("ddot") + 1])
    dot_err = abs(native_dot - dot_ref())
    native_pred = mp.mpf(cert_text[cert_text.index("gp_pred") + 1])
    gp_err = abs(native_pred - gp_predict())
    eval_pos = cert_text.index("evals") + 1
    native_evals = sorted(mp.mpf(cert_text[eval_pos + i]) for i in range(8))
    ref_evals = jacobi_eigenvalues(spd(8))
    eigen_err = max(abs(a - b) for a, b in zip(native_evals, ref_evals))
    bar = mp.mpf("0.0514221")
    worst_force = mp.mpf(0)
    force_rows = 0
    for line in log_text:
        if not line.startswith("rep ") or " q " not in line or " g " not in line:
            continue
        toks = line.split()
        g0 = toks.index("g") + 1
        q0 = toks.index("q") + 1
        grad = [mp.mpf(toks[g0 + i]) for i in range(6)]
        if any(not math.isfinite(float(toks[g0 + i])) for i in range(6)):
            print("nonfinite_gradient")
            return 1
        query = [toks[q0 + i] for i in range(6)]
        oracle = lj_gradient(query)
        for left, right in zip(grad, oracle):
            worst_force = max(worst_force, abs(left - right))
        force_rows += 1
    print(f"mpmath_dps 80 ddot_abs_err {dot_err}")
    print(f"gp_pred_abs_err {gp_err}")
    print(f"dsyevr_eval_abs_err {eigen_err}")
    print(f"force_rows {force_rows}")
    print(f"force_gap_abs {worst_force}")
    print(f"force_bar {bar}")
    ok = (
        dot_err < mp.mpf("1e-14")
        and gp_err < mp.mpf("1e-12")
        and eigen_err < mp.mpf("1e-8")
        and worst_force < bar
        and force_rows > 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
