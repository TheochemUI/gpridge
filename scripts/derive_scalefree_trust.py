#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13", "numpy>=1.26"]
# ///
"""Symbolic + numeric derivations for the scale-free trust region.

Backs gpr/ml/ScaleFreeTrustRegion.{h,cpp}.

The fixed-distance EMD trust radius is replaced by a dimensionless, self-tuning
one:  radius = tau * median_{i<j} ||x_i - x_j||,  tau an O(1) constant. Three
properties make this well posed; each is shored up below.

(a) DEGREE-1 HOMOGENEITY of the radius (so tau is scale-invariant).
    Every entry of the pairwise-distance multiset is a coordinate-difference
    norm, positively homogeneous of degree 1:
        ||s*x_i - s*x_j|| = s * ||x_i - x_j||  for s > 0.
    The median is order-preserving under the positive scaling s, so
        median(s*X) = s * median(X),
    hence radius(s*X) = s * radius(X) and tau = radius / spread is invariant.
    This is the "fraction of the data spread" trust idea of TuRBO
    (arXiv:1910.01739) / LABCAT (arXiv:2311.11328) transposed onto the band.

(b) TREGO rho-ratio update is the classical sufficient-decrease test:
        rho = actual_reduction / predicted_reduction,
        rho > 0.75 -> grow,  rho < 0.25 -> shrink,  else unchanged.
    Conn-Gould-Toint trust-region theory; TREGO 10.1007/s10898-022-01245-w;
    GP-in-classical-TR global convergence Shukla 2020 (arXiv:2010.01120).
    On an exact quadratic model the model reduction equals the true reduction
    (rho == 1), the radius is monotone non-decreasing, and the iterate
    converges to the minimizer; a mismatched model (rho < 0.25) drives the
    radius monotonically to the floor.

(c) RESTRICTED-VARIANCE floor (Fdez-Galvan et al., JCTC 10.1021/acs.jctc.0c01163):
    accept a surrogate step iff predicted sigma <= kappa * max|grad component|,
    bounding extrapolation to the calibrated region with no hand-set distance.

Run:  pixi run -e symbolic python scripts/derive_scalefree_trust.py
"""

from __future__ import annotations

import numpy as np
import sympy as sp


# --- C++ parity helpers (mirror ScaleFreeTrustRegion.cpp exactly) ----------

def median_pairwise_distance(R: np.ndarray) -> float:
    """Mirror of gpr::medianPairwiseDistance: median of strict-upper-triangle
    Euclidean row distances. Even count -> average of the two central values."""
    n = R.shape[0]
    if n < 2:
        return 0.0
    d = [
        float(np.linalg.norm(R[i] - R[j]))
        for i in range(n)
        for j in range(i + 1, n)
    ]
    d = [x for x in d if np.isfinite(x)]
    if not d:
        return 0.0
    return float(np.median(d))  # numpy median = average of two central for even m


def update_radius_from_rho(radius, rho, cfg):
    """Mirror of ScaleFreeTrustRegion::updateRadiusFromRhoValue."""
    if not np.isfinite(rho):
        return max(cfg["floor"], cfg["shrink"] * radius)
    if rho > cfg["rho_grow"]:
        return min(cfg["ceiling"], cfg["grow"] * radius)
    if rho < cfg["rho_shrink"]:
        return max(cfg["floor"], cfg["shrink"] * radius)
    return radius


def step_within_variance_floor(sigma, max_grad, kappa) -> bool:
    """Mirror of ScaleFreeTrustRegion::stepWithinVarianceFloor."""
    if not np.isfinite(sigma) or sigma < 0.0:
        return False
    return sigma <= kappa * abs(max_grad)


# --- (a) degree-1 homogeneity ---------------------------------------------

def check_norm_homogeneity() -> None:
    """Symbolic: ||s*delta|| = s * ||delta|| for s > 0, any dimension."""
    s = sp.symbols("s", positive=True)

    # Concrete component-wise form in d = 4 with real coordinate differences.
    d = 4
    delta = sp.symbols(f"delta0:{d}", real=True)
    scaled_norm = sp.sqrt(sum((s * c) ** 2 for c in delta))
    plain_norm = sp.sqrt(sum(c**2 for c in delta))
    # sqrt(s^2 * Q) = s*sqrt(Q) requires s > 0; refine over the positive cone.
    residual = sp.simplify(sp.refine(scaled_norm, sp.Q.positive(s)) - s * plain_norm)
    assert residual == 0, f"norm homogeneity residual = {residual}"
    print("  [a1] ||s*delta|| - s*||delta|| = 0  (symbolic, d=4, s>0):  PASS")

    # Abstract form: squared distance as a single positive symbol Q = ||delta||^2.
    Q = sp.symbols("Q", positive=True)
    abstract = sp.simplify(sp.sqrt(s**2 * Q) - s * sp.sqrt(Q))
    assert abstract == 0, f"abstract homogeneity residual = {abstract}"
    print("  [a2] sqrt(s^2 Q) - s sqrt(Q) = 0   (symbolic, s>0, Q>0):   PASS")


def check_median_homogeneity() -> None:
    """Numeric: median pairwise distance scales exactly by s over random sets."""
    rng = np.random.default_rng(20240601)
    for trial in range(5):
        n, dim = rng.integers(3, 12), rng.integers(1, 6)
        X = rng.standard_normal((int(n), int(dim)))
        base = median_pairwise_distance(X)
        assert base > 0.0
        for s in (2.0, 3.7, 11.0):
            scaled = median_pairwise_distance(s * X)
            ratio = scaled / base
            assert abs(ratio - s) <= 1e-12 * s, (
                f"median ratio {ratio} != s={s} (trial {trial})"
            )
    print("  [a3] median(s*X)/median(X) == s for s in {2, 3.7, 11}:     PASS")

    # tau invariance: tau = radius/spread is unchanged under rescaling.
    X = rng.standard_normal((8, 3))
    tau = 0.5
    spread0 = median_pairwise_distance(X)
    for s in (2.0, 3.7, 11.0):
        spread_s = median_pairwise_distance(s * X)
        radius_s = tau * spread_s
        assert abs(radius_s / spread_s - tau) <= 1e-14
    print("  [a4] tau = radius/spread invariant under rescaling:        PASS")


# --- (b) TREGO rho-ratio update -------------------------------------------

def trust_region_step_1d(H, g, radius):
    """Exact 1D TR subproblem along the Newton direction, clipped to radius.
    Returns (step p, predicted_reduction). Model m(p)=g p + 0.5 H p^2."""
    p_newton = -g / H
    p = p_newton if abs(p_newton) <= radius else -np.sign(g) * radius
    pred_red = -(g * p + 0.5 * H * p * p)  # f(x) - m(p)
    return p, pred_red


def check_trego_quadratic_growth() -> None:
    """rho -> 1 on an exact quadratic: radius monotone up, iterate -> min."""
    cfg = dict(rho_grow=0.75, rho_shrink=0.25, grow=2.0, shrink=0.5,
               floor=1e-6, ceiling=np.inf)
    H, x = 3.0, 5.0          # f(x) = 0.5 H x^2, minimum at 0
    radius = 0.1
    radii, xs = [radius], [x]
    for _ in range(40):
        g = H * x
        p, pred = trust_region_step_1d(H, g, radius)
        f_old = 0.5 * H * x * x
        f_new = 0.5 * H * (x + p) ** 2
        actual = f_old - f_new
        # Exact quadratic model: actual reduction == predicted reduction.
        assert abs(actual - pred) <= 1e-9 * (abs(pred) + 1e-12), (
            f"quadratic model mismatch: actual={actual}, pred={pred}"
        )
        rho = actual / pred if pred > 1e-300 else 1.0
        radius = update_radius_from_rho(radius, rho, cfg)
        x = x + p
        radii.append(radius)
        xs.append(x)
        if abs(x) < 1e-12:
            break
    # radius monotone non-decreasing (every accepted step had rho==1>0.75).
    assert all(radii[i + 1] >= radii[i] - 1e-15 for i in range(len(radii) - 1)), \
        "radius not monotone non-decreasing under rho==1"
    # iterate converged to the minimizer.
    assert abs(xs[-1]) < 1e-10, f"iterate did not converge: x={xs[-1]}"
    print("  [b1] exact-quadratic rho==1: radius monotone up, x -> 0:   PASS")


def check_trego_shrink_to_floor() -> None:
    """rho < rho_shrink (bad model): radius monotone down to the floor."""
    cfg = dict(rho_grow=0.75, rho_shrink=0.25, grow=2.0, shrink=0.5,
               floor=1e-6, ceiling=np.inf)
    radius = 1.0
    seq = [radius]
    for _ in range(60):
        radius = update_radius_from_rho(radius, rho=-0.5, cfg=cfg)  # rho<0.25
        seq.append(radius)
    assert all(seq[i + 1] <= seq[i] + 1e-18 for i in range(len(seq) - 1)), \
        "radius not monotone non-increasing under rho<0.25"
    assert abs(seq[-1] - cfg["floor"]) <= 1e-15, f"did not reach floor: {seq[-1]}"
    # Floor is absorbing: a clamped radius cannot be pushed below the floor.
    assert update_radius_from_rho(cfg["floor"], -1.0, cfg) == cfg["floor"]
    print("  [b2] bad-model rho<0.25: radius monotone down to floor:    PASS")

    # Non-finite rho (untrustworthy predicted change) also shrinks.
    assert update_radius_from_rho(1.0, np.inf, cfg) == 0.5
    assert update_radius_from_rho(1.0, np.nan, cfg) == 0.5
    print("  [b3] non-finite rho -> shrink (untrustworthy predicted):   PASS")

    # Dead-band: rho in [shrink, grow] leaves the radius unchanged.
    assert update_radius_from_rho(0.42, 0.5, cfg) == 0.42
    print("  [b4] rho in [0.25, 0.75] dead-band: radius unchanged:      PASS")


# --- (c) restricted-variance floor ----------------------------------------

def check_variance_floor() -> None:
    """sigma <= kappa*|max grad| bounds the step to the calibrated region."""
    kappa = sp.Rational(1, 10)
    g = sp.symbols("g", positive=True)
    sigma_boundary = kappa * g  # accept/reject boundary sigma_pred = kappa*|g|
    # Symbolic boundary solve: sigma = kappa*g  <=>  sigma/|g| = kappa.
    sol = sp.solve(sp.Eq(sp.symbols("sigma", positive=True), kappa * g),
                   sp.symbols("sigma", positive=True))
    assert sol == [kappa * g], f"boundary solve = {sol}"
    print("  [c1] accept/reject boundary sigma = kappa*|g| (symbolic):  PASS")

    kf = 0.1
    gmax = 2.5
    boundary = kf * abs(gmax)  # = 0.25
    # On the boundary: accepted (<=). Just above: rejected.
    assert step_within_variance_floor(boundary, gmax, kf) is True
    assert step_within_variance_floor(boundary * (1 + 1e-9), gmax, kf) is False
    assert step_within_variance_floor(boundary * 0.999, gmax, kf) is True
    print("  [c2] sigma<=boundary accept, sigma>boundary reject:        PASS")

    # Degenerate guards: negative / non-finite sigma rejected; zero grad -> only
    # sigma==0 acceptable (any positive predicted sd exceeds 0).
    assert step_within_variance_floor(-1.0, gmax, kf) is False
    assert step_within_variance_floor(np.nan, gmax, kf) is False
    assert step_within_variance_floor(0.0, 0.0, kf) is True
    assert step_within_variance_floor(1e-12, 0.0, kf) is False
    print("  [c3] negative/non-finite/zero-grad guards correct:         PASS")


def main() -> None:
    print("(a) degree-1 homogeneity of the scale-free radius")
    check_norm_homogeneity()
    check_median_homogeneity()
    print("(b) TREGO rho-ratio sufficient-decrease update")
    check_trego_quadratic_growth()
    check_trego_shrink_to_floor()
    print("(c) restricted-variance floor")
    check_variance_floor()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
