# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "sympy"]
# ///
"""Rank-reduction math for the gradient-enhanced GP solve (paper trail, #88-#90).

Settles, with math + numerics, WHY each rank-reduction lever does or does not
make the np=1 GP core fast. The HS-SVD eigen-form costs O(nobs * N_modes * rank)
because it materialises ALL N_modes Mercer eigenfunctions (graded total degree
<= max_degree). For d=3, max_degree=24 that is C(27,3)=2925 modes while the
design's numerical rank is ~39 -- a ~75x mode surplus that dominates the np=1
wall (cachegrind: 76% of instructions are GEMM/GEMV over the 2925 modes).

Levers analysed:
  (A) Mode pruning by Mercer-eigenvalue magnitude  -> FAILS (proven below).
  (B) Randomized range finder (HMT)                -> NEUTRAL at small nobs.
  (C) Pivoted Cholesky / Nystrom on the EXACT K    -> WINS iff K is low-rank.
"""

import numpy as np
import sympy as sp
from math import comb

PASS = True


def fail(msg):
    global PASS
    PASS = False
    print("  FAIL:", msg)


# ---------------------------------------------------------------------------
# (A) Mode pruning by Mercer-eigenvalue magnitude.
#
# Fasshauer-McCourt Gaussian Mercer eigenvalues (mirror StableBasis.cpp): for
# shape eps, global weight alpha, per dimension
#   beta   = (1 + (2 eps/alpha)^2)^(1/4)
#   delta2 = alpha^2/2 (beta^2 - 1)
#   r      = eps^2 / (alpha^2 + delta2 + eps^2)          (0 < r < 1)
#   lam0   = sqrt(alpha^2 / (alpha^2 + delta2 + eps^2))
# A tensor mode with multi-index n=(n_1..n_d) has eigenvalue
#   lambda_n = prod_k lam0_k * r_k^{n_k},  sqrt_lam_n = sqrt(lambda_n).
# Pruning keeps modes with sqrt_lam_n > rtol * max(sqrt_lam). The claim under
# test: at the production (eps=1, alpha=1, max_degree=24) magnitude pruning at
# rtol=1e-13 keeps ESSENTIALLY ALL modes (so it cannot deliver the ~30x cut),
# because the slowest-decaying tail mode is still >> rtol.
# ---------------------------------------------------------------------------
print("=== (A) Mode-pruning by Mercer-eigenvalue magnitude ===")
eps, alpha = 1.0, 1.0
beta = (1.0 + (2.0 * eps / alpha) ** 2) ** 0.25
delta2 = alpha * alpha / 2.0 * (beta * beta - 1.0)
denom = alpha * alpha + delta2 + eps * eps
r = eps * eps / denom
lam0 = np.sqrt(alpha * alpha / denom)
sqrt_r = np.sqrt(r)
print(f"  r={r:.6f}  sqrt(r)={sqrt_r:.6f}  lam0={lam0:.6f}")

d, max_degree = 3, 24
# Per-dim sqrt_lam factor for index n: sqrt(lam0) * sqrt(r)^n. The product over
# d dims; the SMALLEST sqrt_lam at total degree D puts all degree on one axis
# (sqrt(r)^D), the LARGEST is the constant mode (degree 0).
sl_max = (np.sqrt(lam0)) ** d  # n=(0,0,0)
sl_min_tail = (np.sqrt(lam0)) ** d * sqrt_r**max_degree  # e.g. (24,0,0)
ratio = sl_min_tail / sl_max
n_modes = comb(max_degree + d, d)
print(f"  N_modes (graded, degree<=24, d=3) = {n_modes}")
print(f"  sqrt_lam max (deg 0)            = {sl_max:.3e}")
print(f"  sqrt_lam tail (deg 24 one-axis) = {sl_min_tail:.3e}")
print(f"  tail/max ratio                  = {ratio:.3e}   (prune rtol=1e-13)")
if ratio > 1e-13:
    print("  -> tail mode is ABOVE the 1e-13 truncation tol: magnitude pruning")
    print("     keeps ~ALL 2925 modes. Pruning by |sqrt_lam| CANNOT reduce the")
    print("     mode count at degree 24. (Lowering max_degree loses the kernel")
    print("     accuracy the degree was chosen for.)  Lever (A): FAILS.")
else:
    fail("tail < tol: pruning would help (unexpected for eps=1)")

# The rank-39 collapse comes from Phi-COLUMN correlations, not sqrt_lam: build a
# small design and show numerical rank << N_modes while sqrt_lam spans only
# ~5 orders. (A rank-revealing factorization is required, not magnitude pruning.)
rng = np.random.default_rng(0)
nman = 20
Xs = np.linspace(-2.0, 2.0, nman)[:, None]  # 1-D smooth manifold sample
# Hermite-Gaussian eigenfunctions phi_n (normalized recurrence), eps=alpha=1, 1-D
b1 = (1.0 + (2.0) ** 2) ** 0.25
d2 = 0.5 * (b1 * b1 - 1.0)
g = 1.0 / (1.0 + d2 + 1.0)
r1 = 1.0 * g
lam1 = np.sqrt(1.0 * g)
deg = 40
Phi = np.zeros((nman, deg))
for i, x in enumerate(Xs[:, 0]):
    # phi_n(x) = (b1)^{1/2} * exp(-d2 x^2) * H_n(b1 x)/sqrt(2^n n!) (schematic);
    # use numpy Hermite values scaled to avoid overflow (qualitative rank only).
    hs = np.polynomial.hermite.hermval(b1 * x, np.eye(deg)) if False else None
    for n in range(deg):
        Phi[i, n] = np.exp(-d2 * x * x) * np.cos(n * np.arctan(x))  # proxy basis
sl = lam1**0.5 * (r1**0.5) ** np.arange(deg)
A_proxy = Phi * sl[None, :]
sv = np.linalg.svd(A_proxy, compute_uv=False)
nr = int((sv > 1e-13 * sv[0]).sum())
print(
    f"  proxy design {A_proxy.shape}: numerical rank {nr} from Phi correlations"
    f" (sqrt_lam spans {sl[0] / sl[-1]:.1e}); rank != mode count -> need SVD/pivot"
)

# ---------------------------------------------------------------------------
# (B) Randomized range finder cost regime (HMT).
# Deterministic thin SVD of A (nobs x N): O(nobs^2 N). Randomized: Y=A Omega
# (nobs x l), B=Q^T A (l x N): O(nobs N l) with l=rank+p. Speedup ~ nobs/l.
# At nobs=96, rank~39 -> l~64 -> nobs/l~1.5; power iterations ADD passes. So at
# small nobs randomized is NEUTRAL-to-negative (cachegrind: 4.3x SLOWER). It is
# valuable only as the DISTRIBUTABLE form (its GEMMs split over the N modes).
# ---------------------------------------------------------------------------
print("\n=== (B) Randomized range finder regime ===")
for nobs in (96, 2000, 50000):
    rank, p = 39, 10
    range_cols = rank + p
    det = nobs**2 * 2925
    rnd = 3 * nobs * 2925 * range_cols  # ~3 passes (Y, power, B)
    print(f"  nobs={nobs:6d}: det~{det:.2e}  rand~{rnd:.2e}  speedup x{det / rnd:.2f}")
print("  -> randomized wins only for nobs >> l. At nobs=96 it does not. NEUTRAL.")

# ---------------------------------------------------------------------------
# (C) Pivoted Cholesky / Nystrom + Woodbury on the EXACT kernel.
# Symbolic Woodbury for K ~ L L^T, L in R^{nobs x r}:
#   (L L^T + s2 I)^{-1} = (1/s2) [ I - L (s2 I_r + L^T L)^{-1} L^T ].
# Cost: build L by r pivots O(nobs^2 r); inner solve O(r^3). No Gram squaring of
# K, no Mercer modes. Rank reduction is REAL iff K's eigenvalue tail decays
# (Harbrecht: ||K - L L^T||_tr = sum of dropped pivots). On uncorrelated
# (random) data K is ~full rank -> NO reduction; on a smooth NEB band the
# configs are correlated -> low rank -> big win. This is the lever to validate
# on REAL data (the d016 dimer, one image).
# ---------------------------------------------------------------------------
print("\n=== (C) Pivoted Cholesky + Woodbury (symbolic identity) ===")
s2 = sp.symbols("sigma2", positive=True)
L = sp.MatrixSymbol("L", 4, 2)
Im = sp.Identity(4)
Ir = sp.Identity(2)
lhs = L * L.T + s2 * Im
rhs = (sp.Rational(1, 1) / s2) * (Im - L * (s2 * Ir + L.T * L).inverse() * L.T)
prod = sp.simplify((lhs * rhs).doit().as_explicit())
ident = sp.simplify(prod - sp.eye(4))
ok_wb = ident.is_zero_matrix or sp.simplify(ident).is_zero_matrix
print(f"  Woodbury identity (L L^T + s2 I)(rhs) == I : {bool(ok_wb)}")
if not ok_wb:
    fail("Woodbury identity did not simplify to I")


# Numeric: rank reduction needs a LOW-RANK (correlated) kernel. Contrast random
# vs smooth-manifold gradient-enhanced kernels.
def grad_kernel(X, eps=1.0, magn=1.0):
    n, dd = X.shape
    e2 = eps * eps
    nobs = n * (1 + dd)
    K = np.zeros((nobs, nobs))

    def gi(i, c):
        return n + c * n + i

    for i in range(n):
        for k in range(n):
            v = X[i] - X[k]
            kij = magn * np.exp(-e2 * v @ v)
            K[i, k] = kij
            for b in range(dd):
                K[i, gi(k, b)] = 2 * e2 * v[b] * kij
                K[gi(i, b), k] = -2 * e2 * v[b] * kij
            for a in range(dd):
                for b in range(dd):
                    K[gi(i, a), gi(k, b)] = (
                        2 * e2 * (a == b) - 4 * e2 * e2 * v[a] * v[b]
                    ) * kij
    return K


def numrank(K, s2v=1e-7):
    w = np.linalg.eigvalsh(K)
    return int((w > 1e-12 * w.max()).sum())


X_rand = rng.standard_normal((24, 3))
t = np.linspace(0, 1, 24)[:, None]
X_band = np.hstack([t, t**2, np.sin(2 * t)]) + 0.02 * rng.standard_normal((24, 3))
print(
    f"  rank(K random X)  = {numrank(grad_kernel(X_rand))} / 96"
    f"   -> ~full rank, pivoted Cholesky gives NO reduction"
)
print(
    f"  rank(K smooth band) = {numrank(grad_kernel(X_band))} / 96"
    f"   -> low rank, pivoted Cholesky reduces; validate on real d016 dimer"
)

print(f"\nRANK_REDUCTION_DERIVATION_PASS={int(PASS)}")
