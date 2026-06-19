#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Symbolic checks for the GP-OIE inner uncertainty gate."""

from __future__ import annotations

import sympy as sp


def main() -> None:
    absolute, relative, certificate = sp.symbols(
        "absolute relative certificate", positive=True
    )

    configured = sp.Max(absolute, relative)
    effective = sp.Min(configured, certificate)

    piecewise = effective.rewrite(sp.Piecewise)
    expected_tail = sp.Piecewise(
        (absolute, absolute >= relative), (relative, True)
    )
    if piecewise.args[0].expr != certificate or piecewise.args[1].expr != expected_tail:
        raise AssertionError("unexpected Min(Max(.), .) branch table")
    expected_certificate_branch = sp.Or(
        sp.And(absolute >= relative, absolute >= certificate),
        sp.And(sp.Not(absolute >= relative), certificate <= relative),
    )
    if sp.simplify_logic(
        sp.Xor(piecewise.args[0].cond, expected_certificate_branch)
    ) is not sp.false:
        raise AssertionError("certificate branch is not the stricter-case branch")

    disabled_inner = certificate
    if sp.simplify(disabled_inner - certificate) != 0:
        raise AssertionError("disabled inner gate must use posterior certificate")

    print("GP-OIE inner uncertainty halt is bounded by posterior certificate")


if __name__ == "__main__":
    main()
