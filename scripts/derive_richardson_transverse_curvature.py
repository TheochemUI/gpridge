"""Richardson-resolved transverse curvature for the dimer's second-mode test.

Along a unit direction t through the midpoint x, the force component
F(s) = t . grad E(x + s t) is modelled as a polynomial in the displacement
s.  The central difference at separation h,
  c(h) = (F(h) - F(-h)) / (2 h),
loses every even power of s, so for F = F0 + c s + b s^2 + d s^3 + e s^4
  c(h)  = c + d h^2,
  c(2h) = c + 4 d h^2,
and the Richardson combination
  c_R = (4 c(h) - c(2h)) / 3 = c
is exact through quartic force (quintic energy); its error estimate
  delta = (c(2h) - c(h)) / 3 = d h^2
is the truncation term the single-separation estimate carried.  Prints the
identities and the first surviving term for a quintic force.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp

F0, c, b, d, e, f, h, s = sp.symbols("F0 c b d e f h s", real=True)
F = F0 + c * s + b * s**2 + d * s**3 + e * s**4 + f * s**5


def central(sep):
    return sp.expand((F.subs(s, sep) - F.subs(s, -sep)) / (2 * sep))


c_h, c_2h = central(h), central(2 * h)
richardson = sp.expand((4 * c_h - c_2h) / 3)
estimate = sp.expand((c_2h - c_h) / 3)
print("c(h)     =", c_h)
print("c(2h)    =", c_2h)
print("c_R      =", richardson)
print("delta    =", estimate)
assert sp.simplify(richardson.subs(f, 0) - c) == 0
assert sp.simplify(estimate.subs(f, 0) - d * h**2) == 0
# With a quintic force term the extrapolation error is -4 f h^4 while the
# single-separation error is d h^2 + f h^4: the estimate delta still carries
# the h^2 term the decision compares against.
print("c_R - c  =", sp.expand(richardson - c))
print("c(h) - c =", sp.expand(c_h - c))


# One measured side (the dimer axis): the forward difference keeps every
# power, 2 c_f(h) - c_f(2h) is exact through the quadratic force term, and
# c_f(2h) - c_f(h) is the first-order truncation of c_f(h).
def forward(sep):
    return sp.expand((F.subs(s, sep) - F.subs(s, 0)) / sep)


f_h, f_2h = forward(h), forward(2 * h)
forward_richardson = sp.expand(2 * f_h - f_2h)
forward_estimate = sp.expand(f_2h - f_h)
print("c_f(h)   =", f_h)
print("2c_f(h)-c_f(2h) =", forward_richardson)
print("delta_f  =", forward_estimate)
assert sp.simplify(forward_richardson.subs({d: 0, e: 0, f: 0}) - c) == 0
assert sp.simplify(forward_estimate.subs({d: 0, e: 0, f: 0}) - b * h) == 0
