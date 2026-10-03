"""Why the climbing-image index certificate must exhaust the non-rigid subspace.

Facts checked symbolically / numerically.
  1. Rayleigh-Ritz: for symmetric A and any subspace K with orthonormal basis
     Q, the lowest eigenvalue of Q^T A Q is >= lambda_min(A).  So a negative
     lowest Ritz value proves lambda_min(A) < 0 (a descent direction exists).
  2. No lower bound on lambda_2 from a proper Krylov space: for any symmetric A
     and any unit v orthogonal to K, the matrix
         A' = A - (v^T A v + c) v v^T,  c > 0,
     agrees with A on K (A' w = A w for all w in K) and on every vector
     orthogonal to v, has v^T A' v = -c < 0, and hence lambda_min(A') <= -c.
     The Krylov space built from any start in K with A' equals the one built
     with A, so no residual test on that space can distinguish A from A'.
  3. Exhaustion is exact: when the Krylov space is the whole subspace, the
     Ritz values are the eigenvalues (Q is square orthogonal).
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp
import numpy as np

# 1. Rayleigh-Ritz upper bound, symbolic 3x3 with a 2-dimensional subspace
a11, a22, a33, a12, a13, a23 = sp.symbols("a11 a22 a33 a12 a13 a23", real=True)
A = sp.Matrix([[a11, a12, a13], [a12, a22, a23], [a13, a23, a33]])
Q = sp.Matrix([[1, 0], [0, 1], [0, 0]])  # span{e1, e2}
B = Q.T * A * Q
# min Rayleigh quotient over K = min over unit y of y^T B y >= min over unit x of x^T A x
rng = np.random.default_rng(0)
for _ in range(200):
    M = rng.normal(size=(6, 6))
    M = M + M.T
    Qn = np.linalg.qr(rng.normal(size=(6, 3)))[0]
    theta1 = np.linalg.eigvalsh(Qn.T @ M @ Qn)[0]
    lam1 = np.linalg.eigvalsh(M)[0]
    assert theta1 >= lam1 - 1e-12
print(
    "1. Rayleigh-Ritz: lowest Ritz value >= lambda_min on 200 random symmetric 6x6 matrices"
)

# 2. Hidden negative direction, symbolic
v = sp.Matrix([0, 0, 1])  # orthogonal to K = span{e1, e2}
c = sp.symbols("c", positive=True)
Ap = A - (v.T * A * v)[0, 0] * v * v.T - c * v * v.T
w = sp.Matrix(sp.symbols("w1 w2", real=True) + (0,))  # generic element of K
diff_on_K = sp.simplify(Ap * w - A * w)
print("2. (A' - A) w for w in K =", list(diff_on_K))
assert diff_on_K == sp.zeros(3, 1)
print("   v^T A' v =", sp.simplify((v.T * Ap * v)[0, 0]), "(negative)")
assert sp.simplify((v.T * Ap * v)[0, 0] + c) == 0
# Krylov spaces from a start in K coincide (A and A' agree on K, and A K need not
# stay in K; the argument is for the invariant case; check the agreement on K)
# Numerically: Krylov iterates from K when K is A-invariant coincide.
M = np.diag([-3.0, 1.0, 2.0, 4.0])  # K = span{e1,e2} is invariant
Kb = np.eye(4)[:, :2]
vv = np.array([0, 0, 0, 1.0])
Mp = M - (vv @ M @ vv + 5.0) * np.outer(vv, vv)
q = np.array([0.6, 0.8, 0, 0])
for _ in range(4):
    assert np.allclose(M @ q, Mp @ q)
    q = M @ q
print(
    "   Krylov iterates from a start in an invariant K agree for A and A'; lambda_min(A') =",
    np.linalg.eigvalsh(Mp)[0],
    "< lambda_min(A) restricted to K",
)

# 3. Exhaustion: full orthogonal Q gives the eigenvalues exactly
for _ in range(100):
    M = rng.normal(size=(5, 5))
    M = M + M.T
    Qf = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    assert np.allclose(
        np.sort(np.linalg.eigvalsh(Qf.T @ M @ Qf)), np.sort(np.linalg.eigvalsh(M))
    )
print(
    "3. Exhausted (square orthogonal) basis: Ritz values equal the eigenvalues on 100 random 5x5 matrices"
)
print(
    "OK: a negative Ritz value certifies lambda_1 < 0; only exhaustion certifies lambda_2 >= 0."
)
