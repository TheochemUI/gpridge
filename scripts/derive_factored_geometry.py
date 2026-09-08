#!/usr/bin/env python3
"""The derivative blocks of the pair-type distance are separable in the
configuration pair (i, j).

With q_f the inverse distances (features) of one configuration and
J_{f,n} = dq_f/dx_n, the pair-type distance between configurations i and j is
    d_pt(i, j) = sum_{f in pt} (q_f(i) - q_f(j))^2 .
Its derivatives with respect to a coordinate of i (dimension n) and of j
(dimension m) are sums of separable terms:
    d/dx_n(i)              d_pt = 2 c_n(i) - 2 sum_f J_{f,n}(i) q_f(j),   c_n = sum_f J_{f,n} q_f
    d/dx_m(j)              d_pt = 2 c_m(j) - 2 sum_f q_f(i) J_{f,m}(j)
    d^2/dx_n(i) dx_m(j)    d_pt = -2 sum_f J_{f,n}(i) J_{f,m}(j)
so each block over (i, j) is a matrix of rank at most |pt| + 1, built from the
factors Q (n_conf x d_feat) and J_n (n_conf x d_feat) by three small products.
The cached geometry stored three n_conf x n_conf fields per pair type for every
one of the (1+D)(2+D)/2 blocks; the factors are O(n_conf d_feat D).
"""

import sympy as sp

F = 3  # features in the pair type
qi = sp.symbols(f"qi0:{F}")
qj = sp.symbols(f"qj0:{F}")
Jn = sp.symbols(f"Jn0:{F}")  # dq_f/dx_n at configuration i
Jm = sp.symbols(f"Jm0:{F}")  # dq_f/dx_m at configuration j
xn, xm = sp.symbols("x_n x_m")
# model the coordinate dependence through first-order maps q_f(i) = qi_f + Jn_f x_n, q_f(j) = qj_f + Jm_f x_m
qi_x = [qi[f] + Jn[f] * xn for f in range(F)]
qj_x = [qj[f] + Jm[f] * xm for f in range(F)]
d = sum((qi_x[f] - qj_x[f]) ** 2 for f in range(F))
d1 = sp.diff(d, xn).subs({xn: 0, xm: 0})
d2 = sp.diff(d, xm).subs({xn: 0, xm: 0})
d12 = sp.diff(d, xn, xm).subs({xn: 0, xm: 0})
cn = sum(Jn[f] * qi[f] for f in range(F))
cm = sum(Jm[f] * qj[f] for f in range(F))
claims = {
    "d1 = 2 c_n - 2 sum_f Jn_f q_f(j)": sp.simplify(
        d1 - (2 * cn - 2 * sum(Jn[f] * qj[f] for f in range(F)))
    ),
    "d2 = 2 c_m - 2 sum_f q_f(i) Jm_f": sp.simplify(
        d2 - (2 * cm - 2 * sum(qi[f] * Jm[f] for f in range(F)))
    ),
    "d12 = -2 sum_f Jn_f Jm_f": sp.simplify(
        d12 - (-2 * sum(Jn[f] * Jm[f] for f in range(F)))
    ),
}
ok = True
for name, residual in claims.items():
    print(f"{name}: residual {residual}")
    ok = ok and residual == 0
# rank bound: as a matrix over (i, j) each term is an outer product; d1 has 1 + F terms, d12 has F
print("rank(d1) <= F + 1, rank(d2) <= F + 1, rank(d12) <= F  with F =", F)
print("ALL OK" if ok else "FAILED")
raise SystemExit(0 if ok else 1)
