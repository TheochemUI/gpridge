#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.
"""Reject additions to the stable prefix of KernelOperator's vtable."""

from __future__ import annotations

import pathlib
import re
import sys


def main() -> int:
    header = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
    class_body = header.split("class KernelOperator {", 1)[1].split(
        "};\n\n/// Owning fitted mean", 1
    )[0]
    stable_prefix = class_body.split(
        "/// Covariance between one channel at each set of geometry rows.", 1
    )[0]
    virtuals = re.findall(r"\bvirtual\s+[^;(]+(?:\([^;]*\))", stable_prefix)
    expected = [
        "~KernelOperator()",
        "prepareMeanHessian(",
        "prepareCrossCovariance(",
        "prepareJointCovarianceTiles(",
        "prepareMeanHessianVector(",
        "prepareMean(",
        "meanCurvature(",
        "meanHessianVector(",
    ]
    names = [
        next(
            name
            for name in expected
            if name in declaration.replace(" ", "").replace("\n", "")
        )
        for declaration in virtuals
    ]
    if names != expected:
        raise SystemExit(
            "KernelOperator vtable prefix changed: "
            f"expected {expected}, got {names}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
