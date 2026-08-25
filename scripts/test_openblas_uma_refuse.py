#!/usr/bin/env python3
"""Lock the use_openblas + UMA/AOTI configure-error strings.

A silent UMA+OpenBLAS link maps cblas_sgemm_batch and SIGSEGVs at 0x160.
meson.build must still error when libopenblas.a is missing or campaign
libira.so still DT_NEEDs the shared DSO. This check reads the meson
source so the gate cannot be deleted without a test failure.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MESON = ROOT / "meson.build"

REQUIRED = (
    "0x160",
    "inner_small_matrix_thread",
    "use_openblas=true with use_rgpot_uma/use_rgpot_metatomic",
    "needs static libopenblas.a",
    "or keep use_openblas=false",
    "use_openblas=true with UMA/IRA cannot drop libira",
    "DT_NEEDED libopenblas",
)


def main() -> int:
    text = MESON.read_text()
    missing = [needle for needle in REQUIRED if needle not in text]
    if missing:
        print("meson.build missing refuse-OpenBLAS-with-AOTI strings:", file=sys.stderr)
        for needle in missing:
            print(f"  {needle}", file=sys.stderr)
        return 1
    if "error(" not in text:
        print("meson.build has no error() call", file=sys.stderr)
        return 1
    print("test_openblas_uma_refuse: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
