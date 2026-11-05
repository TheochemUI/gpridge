#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem
"""mpmath regression for compensated PredictProduct.

Runs the residual gate, then rounds each dot at 1400 decimal digits.
Hard rows require the live PredictProduct value, the ExactSum value, and
the MPFR rounding to match that cell. CompensatedSum::addProduct is the
Neumaier column. On the Ozaki window it returns 0 while the cell is
2^-300. The overflow-cancellation row is the limit: binary64 products
overflow, and mpmath still returns 2^-1074.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import mpmath as mp

mp.mp.dps = 1400


def binary64(text: str) -> float:
    if text == "nan":
        return math.nan
    return float.fromhex(text)


def same(left: float, right: float) -> bool:
    if math.isnan(left) and math.isnan(right):
        return True
    return left == right and math.copysign(1.0, left) == math.copysign(
        1.0, right
    )


def mp_round(left: list[float], right: list[float]) -> float:
    total = mp.mpf(0)
    for factor_a, factor_b in zip(left, right):
        total += mp.mpf(factor_a) * mp.mpf(factor_b)
    return float(total)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: predict_residual_mpmath.py GATE", file=sys.stderr)
        return 2
    gate = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as tmp:
        json_path = Path(tmp) / "gate.json"
        proc = subprocess.run(
            [str(gate), str(json_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        if proc.returncode != 0:
            print(
                f"summary,mpmath_faults,1,gate_exit,{proc.returncode}",
                file=sys.stderr,
            )
            return 1
        payload = json.loads(json_path.read_text(encoding="utf-8"))

    faults = 0
    limit_gaps = 0
    print(
        "case,role,scheme2,mpmath,abs_live,abs_after,abs_neumaier,"
        "abs_mpfr,status"
    )
    for case in payload["cases"]:
        left = [binary64(value) for value in case["left"]]
        right = [binary64(value) for value in case["right"]]
        rounded = mp_round(left, right)
        live = binary64(case["live"])
        after = binary64(case["after"])
        neumaier = binary64(case["neumaier"])
        mpfr_text = case.get("mpfr", "absent")

        def err(value: float) -> float:
            if same(value, rounded):
                return 0.0
            if not (math.isfinite(value) and math.isfinite(rounded)):
                return math.inf
            return abs(value - rounded)

        status = "pass"
        if case["role"] == "hard":
            if err(live) != 0.0 or err(after) != 0.0:
                status = "FAIL"
                faults += 1
            elif mpfr_text != "absent" and err(binary64(mpfr_text)) != 0.0:
                status = "FAIL"
                faults += 1
        elif case["role"] == "limit" and err(after) != 0.0:
            status = "limit"
            limit_gaps += 1
        mpfr_err = (
            math.nan if mpfr_text == "absent" else err(binary64(mpfr_text))
        )
        rounded_text = rounded.hex() if math.isfinite(rounded) else str(rounded)
        print(
            f"{case['id']},{case['role']},{case['scheme2']},{rounded_text},"
            f"{err(live):.16e},{err(after):.16e},{err(neumaier):.16e},"
            f"{mpfr_err:.16e},{status}"
        )
        if case["id"] == "ozaki-window-inexact":
            if not (
                same(neumaier, 0.0) and same(rounded, 2.0**-300) and same(live, rounded)
            ):
                print("self-check,ozaki-window,FAIL", file=sys.stderr)
                faults += 1
        if case["id"] == "overflow-cancel":
            if not (same(rounded, 2.0**-1074) and math.isnan(live)):
                print("self-check,overflow-cancel,FAIL", file=sys.stderr)
                faults += 1

    tie = float(mp.mpf(2) ** 53 + 1)
    if tie != 2.0**53:
        print("self-check,tie-even,FAIL", file=sys.stderr)
        faults += 1
    residual = (
        mp.mpf(1 + mp.power(2, -52)) * mp.mpf(1 - mp.power(2, -52)) - 1
    )
    if float(residual) != -2.0**-104:
        print("self-check,fma-residual,FAIL", file=sys.stderr)
        faults += 1
    print(
        f"summary,mpmath_faults,{faults},limit_gaps,{limit_gaps},"
        f"dps,{mp.mp.dps},mpmath,{mp.__version__}"
    )
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
