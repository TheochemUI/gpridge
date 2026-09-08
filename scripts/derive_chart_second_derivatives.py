"""Second-order hyperparameter derivative tensors of the pulled-back SE kernel.
k = m exp(-a r^2/2), a = 1/l^2, u = log m, v = log l.  With d_L, d_R, t the
chart contractions (independent of u, v), the joint blocks are
  EE = k, EG = k a d_R, GE = -k a d_L, GG = k (a t - a^2 d_L d_R).
Prints d/dv, d^2/dv^2 of each block as multiples of k, in terms of s = a r^2.
d/du of every block is the block itself, so d^2/du^2 = block and d^2/dudv = d/dv.
"""

import sympy as sp

u, v, r2, dL, dR, t = sp.symbols("u v r2 d_L d_R t", real=True)
m = sp.exp(u)
a = sp.exp(-2 * v)
k = m * sp.exp(-a * r2 / 2)
s = sp.symbols("s", positive=True)
blocks = {
    "EE": k,
    "EG": k * a * dR,
    "GE": -k * a * dL,
    "GG": k * (a * t - a**2 * dL * dR),
}
for name, B in blocks.items():
    d1 = (
        sp.simplify(sp.diff(B, v) / B)
        if name == "EE"
        else sp.simplify(sp.diff(B, v) / k)
    )
    d2 = sp.simplify(sp.diff(B, v, 2) / k)
    d1s = (
        sp.simplify(d1.subs(r2, s / a))
        if name == "EE"
        else sp.simplify(sp.expand(d1).subs(r2, s / a))
    )
    d2s = sp.simplify(sp.expand(d2).subs(r2, s / a))
    print(
        f"{name}: d/dv / k = {sp.factor(d2s * 0 + (sp.expand(sp.diff(B, v) / k).subs(r2, s / a)))}"
    )
    print(f"{name}: d2/dv2 / k = {sp.factor(d2s)}")
