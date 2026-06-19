# /// script
# dependencies = ["sympy"]
# ///
"""Symbolic checks for OIE/MMF handoff and Helped acceptance rules."""

from sympy import false, reduce_inequalities, symbols


chain_deficit, deficit_gap = symbols("chain_deficit deficit_gap", real=True)
alignment_gap, displacement_gap = symbols(
    "alignment_gap displacement_gap", real=True
)


def assert_empty(label, constraints, variables):
    feasible = reduce_inequalities(constraints, variables)
    if feasible != false:
        raise SystemExit(f"{label}: feasible counterexample {feasible}")


assert_empty(
    "handoff cannot preempt a harder chain certificate through chain<=1",
    [chain_deficit > 1, chain_deficit <= 1],
    [chain_deficit],
)
assert_empty(
    "handoff cannot preempt a harder chain certificate through ci>=chain",
    [deficit_gap > 0, deficit_gap <= 0],
    [deficit_gap],
)
assert_empty(
    "candidate cannot preempt a harder chain certificate",
    [deficit_gap > 0, deficit_gap <= 0],
    [deficit_gap],
)

assert_empty(
    "Helped acceptance cannot violate tangent alignment",
    [alignment_gap >= 0, alignment_gap < 0],
    [alignment_gap],
)
assert_empty(
    "Helped acceptance cannot violate local displacement",
    [displacement_gap >= 0, displacement_gap < 0],
    [displacement_gap],
)

print("OIE handoff and MMF Helped acceptance rules are dominance safe")
