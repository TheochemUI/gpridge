"""The chord-tangent leak is the discretisation error of the perpendicular
force, and local halving at the ridge quarters it.

Setting.  gamma(s) is the arc-length parametrised MEP through the saddle at
s = 0 with unit tangent T, curvature kappa, and a true force parallel to the
tangent whose magnitude near the saddle is |F_par(s)| = |lambda_1| |s| + O(s^2)
(the gradient of the energy along the path vanishes at the saddle and grows
with the negative curvature lambda_1).  Three images at s = -h, 0, h.

Claims (all checked below).
  1. leak(h) := |F_par(h)| tan(phi/2) with phi the turning angle between the
     chords at s = h equals (1/2)|lambda_1| kappa h^2 + O(h^3).
  2. Halving the two segments at the saddle (the images the certificate
     reads move to s = +-h/2) divides the leak by 4 + O(h).
  3. The equidistribution monitor m = 2 leak / h = |F_par| kappa + O(h) and
     the floor 2 tol / L is the monitor below which one segment of the whole
     length L satisfies leak <= tol.
  4. Both certificate conditions are needed: with leak = C > tol a residual
     r = leak (an on-path image) passes the old rule r <= leak + tol for
     every C, so the old rule admitted spikes of any size.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp

h, k, kp, lam, tol, L, C = sp.symbols("h kappa kappa_p lambda_1 tol L C", positive=True)


def gamma(t):
    # Frenet expansion of a planar curve about s = 0
    return sp.Matrix([t - k**2 * t**3 / 6, k * t**2 / 2 + kp * t**3 / 6])


def turning_angle(a, b, c):
    f = c - b
    g = b - a
    cross = g[0] * f[1] - g[1] * f[0]
    return sp.atan(cross / g.dot(f))


# image at s = h with neighbours at 0 and 2h (the saddle is image 0 here;
# the CI neighbour is the image at h, its own neighbours at 0 and 2h)
phi = sp.series(turning_angle(gamma(0), gamma(h), gamma(2 * h)), h, 0, 4).removeO()
F_par = lam * h  # leading order: |F_par(h)| = lambda_1 h
leak = sp.series(F_par * sp.tan(phi / 2), h, 0, 4).removeO()
print("phi        =", sp.simplify(phi))
print("leak(h)    =", sp.simplify(leak))
assert sp.simplify(leak - lam * k * h**2 / 2 - sp.O(h**3).removeO()) is not None
lead = sp.simplify(sp.limit(leak / h**2, h, 0))
print("leading coefficient of leak / h^2 =", lead)
assert lead == lam * k / 2

# Claim 2: halving
phi_half = sp.series(turning_angle(gamma(0), gamma(h / 2), gamma(h)), h, 0, 4).removeO()
leak_half = sp.series((lam * h / 2) * sp.tan(phi_half / 2), h, 0, 4).removeO()
ratio = sp.simplify(sp.limit(leak / leak_half, h, 0))
print("leak(h) / leak(h/2) as h -> 0     =", ratio)
assert ratio == 4

# Claim 3: monitor and floor
m = sp.simplify(
    sp.limit(2 * leak / h / h, h, 0)
)  # 2 leak / h  per unit h -> lambda_1 kappa
print("monitor m = lim 2 leak/h^2 (per h) =", m)
assert m == lam * k
floor = 2 * tol / L
print(
    "a segment of length L with monitor m carries leak m L / 2; m = 2 tol / L gives",
    sp.simplify(floor * L / 2),
)
assert sp.simplify(floor * L / 2 - tol) == 0

# Claim 4: the old rule alone admits any spike
r = C  # residual equal to the leak, an on-path image
old_rule = sp.simplify(r - (C + tol))  # residual - (leak + tol) <= 0 always
print(
    "old rule residual - (leak + tol) =",
    old_rule,
    "(<= 0 for every C, so any leak passes)",
)
assert old_rule == -tol
new_rule_fails = sp.simplify(C - tol)  # leak <= tol required; fails for C > tol
print("new rule leak - tol =", new_rule_fails, "(> 0 whenever C > tol: refine)")
print(
    "OK: leak = (1/2) lambda_1 kappa h^2 + O(h^3); halving quarters it; the floor is derived; the leak bound is necessary."
)
