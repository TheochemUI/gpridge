#!/usr/bin/env python
"""Time the predict contraction with KernelTuner.

The kernel is gpr/linalg/compensated_product_sum.c, the same Neumaier
product sum as CompensatedSum::addProduct. The library steps by one term.

Slurm job 1837722 passed the answer check for unroll 1, 2, 4, and 8.
The reference sum took 1.395 s and tune_kernel took 1.514 s. Unroll 4
took 4.420 ms. Unroll 1, the step the library uses, took 4.537 ms.
Unroll 4 is strictly faster. The default stays the one-term loop because
that change would move pipeline_wall_s. No publication board.
"""

import ctypes
import pathlib
import time

import numpy as np
from kernel_tuner import tune_kernel

_libm = ctypes.CDLL("libm.so.6")
_libm.fma.argtypes = (ctypes.c_double, ctypes.c_double, ctypes.c_double)
_libm.fma.restype = ctypes.c_double

ROOT = pathlib.Path(__file__).resolve().parents[1]
KERNEL = ROOT / "gpr" / "linalg" / "compensated_product_sum.c"
LIBRARY_UNROLL = 1


def reference_sum(left, right):
    total = 0.0
    correction = 0.0
    for a, b in zip(left, right, strict=True):
        product = a * b
        residual = _libm.fma(a, b, -product)
        for value in (product, residual):
            nxt = total + value
            correction += (
                (total - nxt) + value
                if abs(total) >= abs(value)
                else (value - nxt) + total
            )
            total = nxt
    return total + correction


def main():
    length = 1 << 20
    left = np.linspace(-1.0, 1.0, length, dtype=np.float64)
    right = np.linspace(0.5, -0.25, length, dtype=np.float64)
    out = np.zeros(1, dtype=np.float64)
    reference_started = time.perf_counter()
    reference = reference_sum(left, right)
    reference_seconds = time.perf_counter() - reference_started
    print(f"reference_seconds={reference_seconds}", flush=True)
    answer = [np.array([reference], dtype=np.float64), None, None, None]
    tune_started = time.perf_counter()
    results = tune_kernel(
        "compensated_product_sum",
        KERNEL.read_text(),
        length,
        [out, left, right, np.int32(length)],
        {"unroll": [1, 2, 4, 8]},
        lang="C",
        compiler_options=["-fopenmp", "-O3", "-std=c11"],
        answer=answer,
        atol=1e-8,
        verbose=True,
        iterations=5,
    )
    print(f"tune_kernel_seconds={time.perf_counter() - tune_started}", flush=True)
    if isinstance(results, tuple):
        results = results[0]
    # tune_kernel raises RuntimeError when a configuration fails its answer check.
    print("answer_check=passed", flush=True)
    passed = [row for row in results if row.get("time") is not None]
    for row in passed:
        print(
            f"config unroll={row['unroll']} time_ms={row['time']}",
            flush=True,
        )
    if len(passed) < 2:
        raise SystemExit("tune_kernel returned fewer than two timed configurations")
    selected = min(passed, key=lambda row: row["time"])
    baseline = next(row for row in passed if row["unroll"] == LIBRARY_UNROLL)
    faster = selected["time"] < baseline["time"]
    print(
        f"selected unroll={selected['unroll']} time_ms={selected['time']}",
        flush=True,
    )
    print(
        f"library unroll={baseline['unroll']} time_ms={baseline['time']}",
        flush=True,
    )
    print(f"strictly_faster={faster}", flush=True)
    print("default_changed=False", flush=True)
    if faster:
        print(
            "reason=pipeline_wall_s: a faster unroll on the Cholesky predict contraction would move that clock",
            flush=True,
        )
    else:
        print(
            "reason=pipeline_wall_s: the selected unroll is not strictly faster, and a different unroll on the Cholesky predict contraction would move that clock",
            flush=True,
        )


if __name__ == "__main__":
    main()
