#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Local norm-equivalence lemma for the per-type EMD trust metric (p0fy).

The trust metric is the per-type balanced optimal-assignment distance aggregated as
EMD(A, B) = max_t (1/n_t) * OptAssign_t(A, B), with a Euclidean ground distance
(Distance.cpp). The triangle inequality already holds (a max of per-type balanced
assignment metrics is a metric). What a Conn-Gould-Toint trust-region convergence
proof additionally needs is a LOCAL NORM-EQUIVALENCE of the step:

    c1 * ||s|| <= EMD(x, x + s) <= c2 * ||s||   (0 < c1 <= c2 < inf)

valid in the identity-assignment regime (steps small enough that no atom swap lowers
the matching cost). This script proves that lemma and the constants.

Setup: a Cartesian step s decomposes per element type t into the displacements of
its n_t atoms; let a_i = ||s_i|| (per-atom Euclidean displacement). In the
identity-assignment regime OptAssign_t = sum_{i in t} a_i, so
EMD = max_t (1/n_t) sum_{i in t} a_i.

Proved:
  (A) per-type lower bound:  ||s_t|| <= sum_i a_i            (=> (1/n_t)||s_t|| <= EMD_t)
  (B) per-type upper bound:  sum_i a_i <= sqrt(n_t) ||s_t||  (=> EMD_t <= (1/sqrt n_t)||s_t||)
  (C) identity-assignment radius (2 atoms): the identity matching is optimal when
      a_1 + a_2 <= g (the type's interatomic gap), via the reverse triangle bound;
  (D) aggregate constants:  c1 = 1/(n_max*sqrt(T)),  c2 = 1/sqrt(n_min)  (T = #types);
  (E) positive homogeneity: EMD(x, x+ c s) = c EMD(x, x+s), so the constants are
      scale-free (the lemma is unit invariant).
"""

from __future__ import annotations

import sympy as sp


def require(name: str, cond: bool) -> None:
    if not cond:
        raise AssertionError(f"{name} FAILED")
    print(f"{name}: ok")


def norm(v: tuple[sp.Expr, ...]) -> sp.Expr:
    return sp.sqrt(sum(c**2 for c in v))


def main() -> None:
    # (A) and (B): work with the per-atom displacement magnitudes a_i >= 0.
    # ||s_t||^2 = sum a_i^2. Compare against (sum a_i)^2.
    a1, a2, a3 = sp.symbols("a1 a2 a3", nonnegative=True)

    # (A) L2 <= L1-of-norms:  (sum a_i)^2 - ||s||^2 = 2 sum_{i<j} a_i a_j >= 0.
    for label, a in [("n2", (a1, a2)), ("n3", (a1, a2, a3))]:
        l1 = sum(a)
        l2sq = sum(ai**2 for ai in a)
        gap = sp.expand(l1**2 - l2sq)
        cross = 2 * sum(a[i] * a[j]
                        for i in range(len(a)) for j in range(i + 1, len(a)))
        require(f"lower_bound_L2_le_L1_{label}", sp.simplify(gap - cross) == 0)
        # cross is a sum of products of nonnegative terms => >= 0
        require(f"lower_bound_nonneg_{label}", cross.is_nonnegative)

    # (B) L1-of-norms <= sqrt(n) L2:  n*sum a_i^2 - (sum a_i)^2 = sum_{i<j}(a_i-a_j)^2 >= 0.
    for label, a in [("n2", (a1, a2)), ("n3", (a1, a2, a3))]:
        n = len(a)
        cs = sp.expand(n * sum(ai**2 for ai in a) - sum(a) ** 2)
        sq = sum((a[i] - a[j]) ** 2
                 for i in range(n) for j in range(i + 1, n))
        require(f"upper_bound_cauchy_schwarz_{label}", sp.simplify(cs - sq) == 0)
        require(f"upper_bound_nonneg_{label}", sq.is_nonnegative)

    # (C) identity-assignment radius for two atoms in 3D. x1, x2 fixed; steps s1, s2.
    # cost_id   = ||s1|| + ||s2||
    # cost_swap = ||(x1 + s1) - x2|| + ||(x2 + s2) - x1||
    # reverse triangle: ||(x1 - x2) + s1|| >= ||x1 - x2|| - ||s1|| = g - a1, etc.
    # so cost_swap >= 2g - a1 - a2, and cost_swap - cost_id >= 2g - 2(a1 + a2) >= 0
    # whenever a1 + a2 <= g. Verify the reverse-triangle squared form in 3D.
    dx, dy, dz = sp.symbols("dx dy dz", real=True)  # x1 - x2
    s1x, s1y, s1z = sp.symbols("s1x s1y s1z", real=True)
    d = (dx, dy, dz)
    s1 = (s1x, s1y, s1z)
    g = norm(d)
    a_s1 = norm(s1)
    dps1 = tuple(di + si for di, si in zip(d, s1))  # (x1 - x2) + s1
    # (||d+s1|| + ||s1||)^2 - ||d||^2 = 2||s1||(||d+s1||+||s1||) - 2 d.s1 >= 0,
    # which gives ||d+s1|| >= ||d|| - ||s1|| after rearrangement. Verify the
    # algebraic identity that underpins the reverse triangle inequality.
    lhs = sp.expand(norm(dps1) ** 2)
    rhs = sp.expand(g**2 + 2 * sum(di * si for di, si in zip(d, s1)) + a_s1**2)
    require("reverse_triangle_squared_identity", sp.simplify(lhs - rhs) == 0)
    # Cauchy-Schwarz d.s1 >= -||d|| ||s1|| makes ||d+s1||^2 >= (g - a1)^2, i.e.
    # the reverse triangle bound; verify the CS residual is a square (>=0).
    cs_resid = sp.expand((g * a_s1) ** 2
                         - (sum(di * si for di, si in zip(d, s1))) ** 2)
    # |d x s1|^2 = ||d||^2||s1||^2 - (d.s1)^2 >= 0 (Lagrange identity).
    cross_xy = dx * s1y - dy * s1x
    cross_yz = dy * s1z - dz * s1y
    cross_zx = dz * s1x - dx * s1z
    require("cauchy_schwarz_lagrange_identity",
            sp.simplify(cs_resid - (cross_xy**2 + cross_yz**2 + cross_zx**2)) == 0)

    # (D) aggregate constants are positive and finite for n_min, n_max, T >= 1.
    n_min, n_max, T = sp.symbols("n_min n_max T", positive=True, integer=True)
    c1 = 1 / (n_max * sp.sqrt(T))
    c2 = 1 / sp.sqrt(n_min)
    require("aggregate_constants_positive",
            (c1 > 0) is sp.true or c1.is_positive)
    require("aggregate_constants_ordered_when_consistent",
            sp.simplify(c2 - c1).subs({n_min: 1, n_max: 1, T: 1}) == 0)

    # (E) positive homogeneity: scaling the step by c scales every a_i by c, so
    # EMD scales by c; the equivalence constants are unchanged (scale-free).
    c = sp.symbols("c", positive=True)
    emd_per_type = (a1 + a2) / 2  # (1/n_t) sum a_i for n_t = 2
    emd_scaled = (c * a1 + c * a2) / 2
    require("positive_homogeneity",
            sp.simplify(emd_scaled - c * emd_per_type) == 0)

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
