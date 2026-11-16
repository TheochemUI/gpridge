#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""mpmath regression for the three compensated predict paths.

Runs the half-ulp gate, then rounds each dot at 1400 decimal digits.
Hard rows require PredictProduct, evaluateStoredProduct, and the eigen
KK'*a contraction to match that cell, and the cell to match Scheme II.
ozaki-window-inexact, alternating-64, and alternating-96 are the rows
where CompensatedSum::addProduct leaves the cell. overflow-cancel is a
hard row: the exact sum is 2^-1074, and the three arms match it.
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
        "case,role,scheme2,mpmath,abs_predict,abs_stored,abs_kka,"
        "abs_neumaier,abs_mpfr,status"
    )
    named = {"ozaki-window-inexact", "alternating-64", "alternating-96"}
    for case in payload["cases"]:
        left = [binary64(value) for value in case["left"]]
        right = [binary64(value) for value in case["right"]]
        rounded = mp_round(left, right)
        scheme = binary64(case["scheme2"])
        predict = binary64(case["predict"])
        stored = binary64(case["stored"])
        kka = binary64(case["kka"])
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
            arm_err = (
                err(predict),
                err(stored),
                err(kka),
                err(scheme),
            )
            if any(value != 0.0 for value in arm_err):
                status = "FAIL"
                faults += 1
            elif mpfr_text != "absent" and err(binary64(mpfr_text)) != 0.0:
                status = "FAIL"
                faults += 1
        elif case["role"] == "limit":
            status = "limit"
            if err(scheme) != 0.0:
                limit_gaps += 1
        mpfr_err = (
            math.nan if mpfr_text == "absent" else err(binary64(mpfr_text))
        )
        rounded_text = rounded.hex() if math.isfinite(rounded) else str(rounded)
        print(
            f"{case['id']},{case['role']},{case['scheme2']},{rounded_text},"
            f"{err(predict):.16e},{err(stored):.16e},{err(kka):.16e},"
            f"{err(neumaier):.16e},{mpfr_err:.16e},{status}"
        )
        if case["id"] in named:
            if not (
                err(predict) == 0.0
                and err(stored) == 0.0
                and err(kka) == 0.0
                and err(scheme) == 0.0
                and err(neumaier) != 0.0
            ):
                print(f"self-check,{case['id']},FAIL", file=sys.stderr)
                faults += 1
        if case["id"] == "ozaki-window-inexact" and not (
            same(neumaier, 0.0) and same(rounded, 2.0**-300)
        ):
            print("self-check,ozaki-window,FAIL", file=sys.stderr)
            faults += 1
        if case["id"] == "overflow-cancel":
            if not (
                same(rounded, 2.0**-1074)
                and same(predict, rounded)
                and same(stored, rounded)
                and same(kka, rounded)
                and same(scheme, rounded)
            ):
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
