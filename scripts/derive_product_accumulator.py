#!/usr/bin/env python3
"""Check the product window bounds and cancellation identities with SymPy."""

from pathlib import Path
import re

import sympy as sp


def main():
    header = (
        Path(__file__).resolve().parents[1] / "gpr/linalg/OzakiSchemeII.h"
    ).read_text()
    moduli = [
        sp.Integer(value) for value in re.findall(r"case \d+:\s*return (\d+)u;", header)
    ]
    assert len(moduli) == 8
    assert all(sp.gcd(a, b) == 1 for i, a in enumerate(moduli) for b in moduli[i + 1 :])
    shift = int(re.search(r"kSchemeIIMaxShift = (\d+)", header).group(1))
    count = int(re.search(r"kMaxTerms = (\d+)", header).group(1))
    bound = count * (sp.Integer(2) ** 53 - 1) ** 2 * 2**shift
    assert 2 * bound < sp.prod(moduli)
    minimum = int(re.search(r"kMinExponent = (-?\d+)", header).group(1))
    accumulator = header.split("struct ExactProductAccumulator", 1)[1]
    limbs = int(re.search(r"kLimbs = (\d+)", accumulator).group(1))
    assert minimum <= 2 * (-1074 - 52) - shift
    assert minimum + 64 * limbs >= 2048 + 31
    epsilon = sp.Symbol("epsilon")
    assert sp.expand((1 + epsilon) * (1 - epsilon) - 1) == -(epsilon**2)
    assert sp.Rational(2) ** 54 + 1 - sp.Rational(2) ** 54 == 1
    m, u = sp.symbols("m u", positive=True)
    gamma = (m - 1) * u / (1 - (m - 1) * u)
    assert sp.simplify(gamma / (1 - gamma) - (m - 1) * u / (1 - 2 * (m - 1) * u)) == 0
    margin = 2 * m * u - gamma / (1 - gamma)
    assert (
        sp.simplify(margin * (1 - 2 * (m - 1) * u) - u * (m + 1 - 4 * m * (m - 1) * u))
        == 0
    )
    unit = sp.Rational(1, 2**53)
    assert 4 * (2**32 - 1) * unit < 1
    assert 2 * (-400 - 52) > -1022
    assert 2 * 400 + 32 < 1024
    print(
        "coprime moduli, signed CRT bound, accumulator capacity, cancellation identities, rounding certificate bound: passed"
    )


if __name__ == "__main__":
    main()
