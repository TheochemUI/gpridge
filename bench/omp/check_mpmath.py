#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""High-precision checks for the OpenBLAS dot, covariance eigenpairs, and a small GP."""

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
            angle = mp.mpf("0.5") * mp.atan2(2 * mat[p, q], mat[q, q] - mat[p, p])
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
    return acc, k


def gp_bound(prediction, kernel):
    singular = mp.svd_r(kernel, compute_uv=False)
    cond = max(singular) / min(singular)
    # A factored solve of an n-by-n kernel moves about n^2 roundoffs,
    # amplified by the condition of that kernel.
    return gamma_n(kernel.rows * kernel.rows) * cond * abs(prediction)


def unit_roundoff():
    return mp.mpf(2) ** -53


def gamma_n(n):
    u = unit_roundoff()
    return (n * u) / (1 - n * u)


def library_factors(tokens):
    order = int(tokens[tokens.index("lib_order") + 1])
    if order <= 0:
        return None
    k0 = tokens.index("lib_kstar") + 1
    a0 = tokens.index("lib_alpha") + 1
    scale = mp.mpf(tokens[tokens.index("lib_scale") + 1])
    center = mp.mpf(tokens[tokens.index("lib_mean") + 1])
    terms = [mp.mpf(tokens[k0 + i]) * mp.mpf(tokens[a0 + i]) for i in range(order)]
    acc = mp.fsum(terms)
    mag = mp.fsum(abs(term) for term in terms)
    # A binary64 dot of n terms, one scale, and one add of the mean.
    bound = gamma_n(order) * mag * abs(scale)
    bound += unit_roundoff() * abs(scale * acc)
    bound += unit_roundoff() * abs(scale * acc + center)
    return scale * acc + center, order, bound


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
    sr6 = sr2**3
    sr12 = sr6**2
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
    gp_ref, gp_kernel = gp_predict()
    gp_err = abs(native_pred - gp_ref)
    lib_threads = int(cert_text[cert_text.index("lib_threads") + 1])
    lib_blas = int(cert_text[cert_text.index("lib_blas") + 1])
    predict_api = mp.mpf(cert_text[cert_text.index("predict_api") + 1])
    factor_api = mp.mpf(cert_text[cert_text.index("factor_api") + 1])
    ozaki_pred = mp.mpf(cert_text[cert_text.index("ozaki_pred") + 1])
    exact_pred = mp.mpf(cert_text[cert_text.index("exact_pred") + 1])
    packed = library_factors(cert_text)
    if packed is None:
        lib_ref, lib_order, lib_bound = None, None, mp.mpf("inf")
    else:
        lib_ref, lib_order, lib_bound = packed
    lib_err = abs(predict_api - lib_ref) if lib_ref is not None else mp.mpf("inf")
    factor_err = abs(factor_api - lib_ref) if lib_ref is not None else mp.mpf("inf")
    ozaki_err = abs(ozaki_pred - lib_ref) if lib_ref is not None else mp.mpf("inf")
    exact_err = abs(exact_pred - lib_ref) if lib_ref is not None else mp.mpf("inf")
    api_gap = abs(predict_api - factor_api)
    # ExactSum holds the integer product sum. The production prediction
    # must sit inside the same gamma_n ball as that exact dot.
    eval_pos = cert_text.index("evals") + 1
    native_evals = sorted(mp.mpf(cert_text[eval_pos + i]) for i in range(8))
    ref_evals = jacobi_eigenvalues(spd(8))
    eigen_err = max(abs(a - b) for a, b in zip(native_evals, ref_evals))
    fro = mp.sqrt(mp.fsum(abs(spd(8)[i, j]) ** 2 for i in range(8) for j in range(8)))
    eigen_bound = gamma_n(8 * 8) * fro
    # Baker band stop. The production fmax in bench/baselines/baker_irc_rg.py
    # is 0.0514221 electronvolts per angstrom. A force error above that
    # bar can flip the band convergence test, so the gap must stay under it.
    bar = mp.mpf("0.0514221")
    bar_source = "baker_band_fmax"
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
    dot_bound = gamma_n(32) * abs(dot_ref())
    gp_tol = gp_bound(gp_ref, gp_kernel)
    print(f"mpmath_dps 80 ddot_abs_err {dot_err} ddot_bound {dot_bound}")
    print(f"gp_pred_abs_err {gp_err} gp_bound {gp_tol}")
    print(
        f"predict_api_abs_err {lib_err} factor_api_abs_err {factor_err} "
        f"ozaki_abs_err {ozaki_err} exact_abs_err {exact_err} "
        f"api_gap {api_gap} lib_bound {lib_bound} "
        f"lib_threads {lib_threads} lib_blas {lib_blas} lib_order {lib_order}"
    )
    print(f"eigenvalue_abs_err {eigen_err} eigen_bound {eigen_bound}")
    print(f"force_rows {force_rows}")
    print(f"force_gap_abs {worst_force}")
    print(f"force_bar {bar} force_bar_source {bar_source}")
    print("lean_gap no Lean lemma is in this kit")
    ok = (
        dot_err <= dot_bound
        and gp_err <= gp_tol
        and lib_err <= lib_bound
        and factor_err <= lib_bound
        and ozaki_err <= lib_bound
        and exact_err <= lib_bound
        and api_gap <= lib_bound
        and lib_threads == 4
        and lib_blas == 1
        and int(cert_text[cert_text.index("eigen_blas_threads") + 1]) == 1
        and lib_order is not None
        and lib_order > 1
        and eigen_err <= eigen_bound
        and worst_force < bar
        and force_rows > 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
