"""RTR-tCG on the band: the two identities the stepper relies on.

1. Trapezoid actual decrease.  For a quadratic f(x) = g^T x + 1/2 x^T H x
   the line integral of the gradient along the step eta equals the exact
   decrease: f(x) - f(x + eta) = -1/2 (grad f(x) + grad f(x + eta))^T eta.
   The NEB force is not a gradient once springs and the climbing reflection
   enter; the trapezoid rule is then the work done by the field along the
   step, which is what the reduction ratio compares with the model.
2. Boundary root.  tau = (-e.d + sqrt((e.d)^2 - d.d (e.e - r^2))) / d.d
   satisfies |eta + tau delta|^2 = r^2 and is the non-negative root when
   |eta| <= r.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp

n = 3
x = sp.Matrix(sp.symbols("x1:4", real=True))
eta = sp.Matrix(sp.symbols("e1:4", real=True))
g = sp.Matrix(sp.symbols("g1:4", real=True))
Hs = sp.symbols("h11 h12 h13 h22 h23 h33", real=True)
H = sp.Matrix([[Hs[0], Hs[1], Hs[2]], [Hs[1], Hs[3], Hs[4]], [Hs[2], Hs[4], Hs[5]]])


def f(p):
    return (g.T * p)[0, 0] + sp.Rational(1, 2) * (p.T * H * p)[0, 0]


def grad(p):
    return g + H * p


exact = f(x) - f(x + eta)
trap = -sp.Rational(1, 2) * ((grad(x) + grad(x + eta)).T * eta)[0, 0]
assert sp.simplify(exact - trap) == 0
print("1. trapezoid line integral = exact decrease for every quadratic (symbolic, 3D)")

ee, ed, dd, r = sp.symbols("ee ed dd r", positive=True)
disc = ed**2 - dd * (ee - r**2)
tau = (-ed + sp.sqrt(disc)) / dd
norm2 = ee + 2 * tau * ed + tau**2 * dd
assert sp.simplify(norm2 - r**2) == 0
print("2. |eta + tau delta|^2 = r^2 at tau = (-e.d + sqrt(disc))/d.d")
# non-negativity when |eta| <= r: disc >= ed^2 so sqrt(disc) >= |ed| >= ed
tau_at = tau.subs(ee, r**2)  # boundary case |eta| = r: tau = (-ed + |ed|)/dd >= 0
print(
    "   at |eta| = r: tau =", sp.simplify(tau_at), "(0 for ed >= 0, positive otherwise)"
)
print("OK")
