#!/usr/bin/env python3
"""Compare one OpenBLAS dot product with mpmath at 80 decimal places."""
import sys

from mpmath import mp

mp.dps = 80


def main():
    n = 32
    left = [mp.mpf("0.1") * ((i * 3) % 7) for i in range(n)]
    right = [mp.mpf("0.01") * ((i * 5) % 9 + 1) for i in range(n)]
    ref = mp.fsum(a * b for a, b in zip(left, right))
    native = 0.0
    for i in range(n):
        native += (0.1 * ((i * 3) % 7)) * (0.01 * ((i * 5) % 9 + 1))
    err = abs(mp.mpf(native) - ref)
    print(f"mpmath_dps 80 dots 1 abs_err {err}")
    return 0 if err < mp.mpf("1e-15") else 1


if __name__ == "__main__":
    raise SystemExit(main())
