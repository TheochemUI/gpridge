"""Force samples determine a quadratic rotation plane without energy values."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp

a, b, c, theta, phi = sp.symbols("a b c theta phi", real=True)
hessian = sp.Matrix([[a, b], [b, c]])
axis = sp.Matrix([sp.cos(theta), sp.sin(theta)])
tangent = axis.diff(theta)
rayleigh = (axis.T * hessian * axis)[0]
force = -2 * (tangent.T * hessian * axis)[0]
assert sp.trigsimp(sp.diff(rayleigh, theta) + force) == 0
assert (
    sp.trigsimp(force - ((a - c) * sp.sin(2 * theta) - 2 * b * sp.cos(2 * theta))) == 0
)
f0 = force.subs(theta, 0)
fp = force.subs(theta, phi)
assert sp.simplify(-f0 / 2 - b) == 0
assert sp.trigsimp((fp - f0 * sp.cos(2 * phi)) / sp.sin(2 * phi) - (a - c)) == 0

# Opposite displacements of two atoms span the internal Cartesian subspace.
identity = sp.eye(3)
projector = (
    sp.BlockMatrix([[identity, -identity], [-identity, identity]]).as_explicit() / 2
)
noise = sp.Matrix(sp.symbols("nx ny nz", real=True))
rigid_noise = noise.col_join(noise)
assert projector * rigid_noise == sp.zeros(6, 1)
assert projector * projector == projector

# A skew force error supplies a nonzero rotation floor at every orientation.
curvature, error = sp.symbols("curvature error", real=True)
skew = sp.Matrix([[0, -1], [1, 0]])
measured_action = (curvature * sp.eye(2) + error * skew) * axis
assert sp.trigsimp((axis.T * measured_action)[0] - curvature) == 0
residual = measured_action - curvature * axis
assert sp.trigsimp((residual.T * residual)[0] - error**2) == 0
print("Verified plane force derivative, reconstruction, and rigid-noise projection.")
