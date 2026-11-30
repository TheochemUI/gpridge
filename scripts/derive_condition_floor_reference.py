#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.
"""Exact reference for the condition floor of the stable basis.

The floor is f = (n eps s2_max - s2_min) / (1 - n eps) with s2_max and s2_min
the squares of the largest and smallest singular values (s2_min = 0 when the
retained spectrum does not span the observations). It is evaluated here in
exact rational arithmetic. Three binary64 values are printed per case:

  exact_up   the smallest binary64 not below f. The stored floor must not be
             below it.
  directed   the stored floor: s2_max, n eps s2_max and the quotient rounded
             up, s2_min and 1 - n eps rounded down, the difference up.
  nearest    the round-to-nearest evaluation the floor used before, with
             kappa = 1/(n eps). It lies below exact_up in the printed cases.

Run with --cpp to print the constants the C++ test pins.
"""

import math
import sys
from fractions import Fraction

EPS = 2.0**-52


def up(x: Fraction) -> float:
    d = float(x)
    if Fraction(d) < x:
        d = math.nextafter(d, math.inf)
    return d


def down(x: Fraction) -> float:
    d = float(x)
    if Fraction(d) > x:
        d = math.nextafter(d, -math.inf)
    return d


def exact_floor(sr, nobs):
    neps = Fraction(max(1, nobs)) * Fraction(EPS)
    s2_max = Fraction(sr[0]) ** 2
    s2_min = Fraction(0) if len(sr) < nobs else Fraction(sr[-1]) ** 2
    return (neps * s2_max - s2_min) / (1 - neps)


def nearest_floor(sr, nobs):
    neps = max(1, nobs) * EPS
    kappa = 1.0 / neps
    s2_max = sr[0] * sr[0]
    s2_min = 0.0 if len(sr) < nobs else sr[-1] * sr[-1]
    return (s2_max - kappa * s2_min) / (kappa - 1.0)


def directed_floor(sr, nobs):
    neps = Fraction(max(1, nobs)) * Fraction(EPS)
    s2_max = up(Fraction(sr[0]) ** 2)
    s2_min = 0.0 if len(sr) < nobs else down(Fraction(sr[-1]) ** 2)
    top = up(neps * Fraction(s2_max))
    numerator = up(Fraction(top) - Fraction(s2_min))
    denominator = down(1 - neps)
    return up(Fraction(numerator) / Fraction(denominator))


# (retained singular values as hexfloats, observations). Each is a case where
# the round-to-nearest evaluation falls below the exact floor. The first two
# do not span the observations, the others do.
CASES = [
    (["0x1.c33a583504c3cp-2"], 4),
    (["0x1.c88467be4aeb6p+0", "0x1.764819c1f19cbp-2"], 40),
    (
        [
            "0x1.6d4246492be22p+1",
            "0x1.f4f1b2c109597p+0",
            "0x1.d0de0d8143b6fp+0",
            "0x1.acbb8c862b658p-30",
        ],
        4,
    ),
    (["0x1.0d7491d7d2317p+1", "0x1.65b2baec0a29ap+0", "0x1.a30f514a2ee09p-28"], 3),
    (
        [
            "0x1.d97bd59056820p+0",
            "0x1.8ed23fbdaa7dcp+0",
            "0x1.df12d465b8d3ep-1",
            "0x1.4842ec03ba56bp-30",
        ],
        4,
    ),
    (["0x1.e850450c581bbp+0", "0x1.1794b2c898faap+0"], 40),
]


def main():
    for k, (hex_sr, nobs) in enumerate(CASES):
        sr = [float.fromhex(v) for v in hex_sr]
        f = exact_floor(sr, nobs)
        row = {
            "exact_up": up(f),
            "directed": directed_floor(sr, nobs),
            "nearest": nearest_floor(sr, nobs),
        }
        if "--cpp" in sys.argv:
            print(f"// case {k}: n = {nobs}, spectrum = {hex_sr}")
            for name, value in row.items():
                print(f"//   {name} = {value.hex()}  ({value!r})")
        else:
            print(k, {key: value.hex() for key, value in row.items()})
        assert row["directed"] >= row["exact_up"]
        assert row["nearest"] < row["exact_up"]


if __name__ == "__main__":
    main()
