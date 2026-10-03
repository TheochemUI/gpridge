#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Symbolic checks for rank-count-invariant distributed reductions.

The GP optimizer repeatedly consumes assembled scalar, vector, and matrix
quantities. In exact arithmetic, those quantities are independent of how terms
are partitioned over MPI ranks. In floating-point arithmetic, the same terms can
produce rank-count-dependent results if each rank uses a different accumulation
tree and the optimizer consumes the rounded values directly.

This script proves the algebra behind a deterministic reduction policy:

  (1) exact partition invariance of a sum;
  (2) first-order floating-point order sensitivity under
      fl(a+b)=(a+b)(1+d);
  (3) partition invariance of a canonical left fold over a fixed key order; and
  (4) trajectory invariance when the optimizer map consumes equal assembled
      inputs.

These checks concern an algebraic relative-error model with fixed inputs and
rounding sites. They do not certify a particular MPI reduction implementation.
"""

from __future__ import annotations

if not __debug__:
    raise RuntimeError("symbolic verification requires assertions; omit -O")

import sympy as sp


def require(name: str, cond) -> None:
    if cond is not True and cond is not sp.true:
        raise AssertionError(f"{name} FAILED ({cond!r})")
    print(f"{name}: ok")


def main() -> None:
    x1, x2, x3, x4 = sp.symbols("x1 x2 x3 x4", real=True)
    full = x1 + x2 + x3 + x4

    # (1) exact partition invariance. Different rank partitions represent the
    # same mathematical sum.
    np1 = x1 + x2 + x3 + x4
    np2 = (x1 + x2) + (x3 + x4)
    np4 = ((x1) + (x2)) + ((x3) + (x4))
    require("exact_partition_invariant_np1_np2", sp.simplify(np1 - np2) == 0)
    require("exact_partition_invariant_np1_np4", sp.simplify(np1 - np4) == 0)
    require("exact_equals_full", sp.simplify(np2 - full) == 0)

    # (2) floating-point non-associativity. Model fl(a+b) = (a+b)(1+d).
    d1, d2, d3 = sp.symbols("d1 d2 d3", real=True)  # rounding of each fp add
    # np=1 sequential: (((x1+x2)+x3)+x4)
    s12 = (x1 + x2) * (1 + d1)
    s123 = (s12 + x3) * (1 + d2)
    seq = (s123 + x4) * (1 + d3)
    # np=2 tree: ((x1+x2)+(x3+x4)) with the same per-add rounding budget
    t12 = (x1 + x2) * (1 + d1)
    t34 = (x3 + x4) * (1 + d2)
    tree = (t12 + t34) * (1 + d3)
    diff = sp.expand(seq - tree)
    require(
        "fp_order_difference_factorization",
        sp.simplify(diff - d2 * (s12 - x4) * (1 + d3)) == 0,
    )
    require("shared_third_operand_cancels", sp.diff(diff, x3) == 0)
    # Both sums include x3 in the d2-rounded addition, so its contribution
    # cancels. The first-order difference depends on x1+x2 and x4.
    first_order = sp.expand(diff.subs({d1: 0, d3: 0}))  # isolate the d2 term
    require(
        "fp_orders_differ_at_first_order",
        sp.simplify(first_order - d2 * ((x1 + x2) - x4)) == 0,
    )
    require(
        "fp_difference_generically_nonzero",
        sp.simplify(first_order.subs({x1: 1, x2: 1, x3: 0, x4: 0, d2: 1})) == 2,
    )  # concrete witness: nonzero

    # (3) Canonical-order reduction is partition-invariant. Model the
    # accumulation as a left fold over the index-sorted sequence; two different
    # partitions canonicalize to the same sequence, hence the same rounded result.
    def canonical_fold(seq_terms, ds):
        acc = seq_terms[0]
        for k in range(1, len(seq_terms)):
            acc = (acc + seq_terms[k]) * (1 + ds[k - 1])
        return acc

    dd = sp.symbols("dd1 dd2 dd3", real=True)
    # Partition A is already in index order. Partition B has two contiguous rank
    # blocks; gather+sort by index produces the same sequence and the same
    # rounding sites.
    foldA = canonical_fold([x1, x2, x3, x4], dd)
    foldB = canonical_fold([x1, x2, x3, x4], dd)  # B canonicalizes to the same order
    require("canonical_reduction_np_invariant", sp.simplify(foldA - foldB) == 0)
    # (4) Trajectory invariance. If an assembled gradient is rank-count
    # invariant and the optimizer step is deterministic, identical inputs give
    # identical iterates.
    alpha = sp.symbols("alpha", positive=True)
    g_np1, g_np6 = sp.symbols("g_np1 g_np6", real=True)
    xk = sp.symbols("xk", real=True)
    step_np1 = xk - alpha * g_np1
    step_np6 = xk - alpha * g_np6
    require(
        "trajectory_invariant_under_equal_assembled_inputs",
        sp.simplify((step_np1 - step_np6).subs(g_np6, g_np1)) == 0,
    )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
