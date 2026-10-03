"""Chord-tangent bound for the NEB upwind tangent (no free constants).

Claim. Let gamma(s) be a C^3 arc-length parametrised curve (the MEP), and
R_{i-1}, R_i, R_{i+1} three consecutive images on it with arc spacings h.
Let tau_i be the chord (R_{i+1}-R_i)/|R_{i+1}-R_i| (the upwind tangent at a
CI neighbour points at the CI, i.e. along one chord), and phi_i the turning
angle between consecutive chords. Then

  angle(tau_i, gamma'(s_i)) = kappa h / 2 + O(h^2),   phi_i = kappa h + O(h^2),

so angle(tau_i, gamma') = phi_i/2 + O(h^2).  For an image ON the MEP the true
force is parallel to gamma'; projected on the chord it splits into
|F| cos(phi_i/2) along and |F| sin(phi_i/2) across, so the across (chord-
perpendicular) residual equals the MEASURED along-chord component times
tan(phi_i/2), with no dependence on |F| itself.  Exact for a circular arc with
equal spacing (angle = phi/2 identically).  bandDiscretizationCertificateHolds
uses |F_along| tan(phi/2) + tol as the admissible chord-perpendicular residual.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import math

import sympy as sp

s, h, k, kp = sp.symbols("s h kappa kappa_p", positive=True)


# Frenet expansion of a planar curve about s=0 (curvature k, k' = kp)
# gamma(s) = T*(s - k^2 s^3/6) + N*(k s^2/2 + kp s^3/6) + O(s^4)
def gamma(t):
    return sp.Matrix([t - k**2 * t**3 / 6, k * t**2 / 2 + kp * t**3 / 6])


Rm, R0, Rp = gamma(-h), gamma(0), gamma(h)
chord_f = Rp - R0  # forward chord at R_i
chord_b = R0 - Rm  # backward chord
T = sp.Matrix([1, 0])  # true tangent at R_i


def angle(u, v):
    cross = u[0] * v[1] - u[1] * v[0]
    return sp.atan(cross / u.dot(v))


a_chord = sp.series(angle(T, chord_f), h, 0, 3).removeO()
phi = sp.series(angle(chord_b, chord_f), h, 0, 3).removeO()
print("angle(true tangent, forward chord) =", sp.simplify(a_chord))
print("turning angle phi                  =", sp.simplify(phi))
print(
    "phi/2 - angle                      =",
    sp.simplify(sp.series(phi / 2 - angle(T, chord_f), h, 0, 3).removeO()),
)
# Exactness on a circle of radius r with equal angular spacing d
r, d = sp.symbols("r delta", positive=True)


def circ(t):
    return sp.Matrix([r * sp.sin(t), r * (1 - sp.cos(t))])


cf = circ(d) - circ(0)
cb = circ(0) - circ(-d)
print(
    "circle: angle(T, chord) =",
    sp.simplify(angle(T, cf)),
    " phi =",
    sp.simplify(angle(cb, cf)),
)
# Perpendicular leak: F parallel to true tangent, seen through chord tangent
F = sp.symbols("F", positive=True)
tau = cf / sp.sqrt(cf.dot(cf))
Fvec = F * T
leak = sp.simplify(
    sp.sqrt((Fvec - Fvec.dot(tau) * tau).dot(Fvec - Fvec.dot(tau) * tau))
)

for dd in (0.05, 0.3, 1.0):
    num = float(leak.subs({F: 1.0, d: dd}))
    assert abs(num - math.sin(dd / 2)) < 1e-12, (dd, num)
print(
    "circle: |F_perp through chord| = F*sin(phi/2) verified numerically at delta = 0.05, 0.3, 1.0"
)
along = sp.simplify(Fvec.dot(tau))
for dd in (0.05, 0.3, 1.0):
    assert (
        abs(float((along * sp.tan(d / 2)).subs({F: 1.0, d: dd})) - math.sin(dd / 2))
        < 1e-12
    )
print("circle: F_perp = F_along * tan(phi/2) verified numerically")
assert sp.simplify(a_chord - h * k / 2 - h**2 * kp / 6) == 0
assert sp.simplify(phi - h * k) == 0
print(
    "general curve: chord angle = kappa*h/2 + O(h^2), turning angle = kappa*h + O(h^3): verified"
)
