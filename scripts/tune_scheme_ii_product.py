#!/usr/bin/env python
"""Time the Ozaki Scheme II predict product with KernelTuner.

The kernel is gpr/linalg/scheme_ii_product.cu. It scales the operands, multiplies
residues with kernel_float::vec, reconstructs one integer with the Chinese
Remainder Theorem, and unscales. VEC_LEN is the kernel_float vector length.

The answer is a decimal sum of the binary64 products. That sum is neither
Scheme II nor CompensatedSum::addProduct.

Job 1837984 passed that check for VEC_LEN 1, 2, and 4 at block sizes 32 and
128. VEC_LEN 1 and block_size_x 32 took 1.6166034426007951 ms. The compensated
product on the same 96 terms has absolute error 2.267880e-24 and took
0.13087802035006463 ms. Scheme II matched the decimal reference, so its
absolute error is 0. The reference sum took 0.0003466900088824332 s and
tune_kernel took 7.315816963993711 s. The default stays the compensated sum
because this kernel on the Cholesky path would move pipeline_wall_s.
No publication board.
"""

import ctypes
import os
import pathlib
import time
from decimal import Decimal, localcontext

import numpy as np
from kernel_tuner import tune_kernel

_libm = ctypes.CDLL("libm.so.6")
_libm.fma.argtypes = (ctypes.c_double, ctypes.c_double, ctypes.c_double)
_libm.fma.restype = ctypes.c_double

ROOT = pathlib.Path(__file__).resolve().parents[1]
KERNEL = ROOT / "gpr" / "linalg" / "scheme_ii_product.cu"
LINALG = ROOT / "gpr" / "linalg"


def higher_precision_sum(left, right):
    with localcontext() as ctx:
        ctx.prec = 80
        total = Decimal(0)
        for raw_left, raw_right in zip(left, right, strict=True):
            total += Decimal(float(raw_left)) * Decimal(float(raw_right))
        return float(total)


def shipped_sum(left, right):
    total = 0.0
    correction = 0.0
    for left_value, right_value in zip(left, right, strict=True):
        product = left_value * right_value
        residual = _libm.fma(left_value, right_value, -product)
        for value in (product, residual):
            nxt = total + value
            correction += (
                (total - nxt) + value
                if abs(total) >= abs(value)
                else (value - nxt) + total
            )
            total = nxt
    return total + correction


def alternating_pi(length):
    pi = float(np.pi)
    e = float(np.e)
    left = np.zeros(length, dtype=np.float64)
    right = np.zeros(length, dtype=np.float64)
    pairs = (length - 2) // 2
    term = 0
    for _pair in range(pairs):
        left[term] = pi * 1.0e8
        right[term] = e
        term += 1
        left[term] = -pi * 1.0e8
        right[term] = e
        term += 1
    left[length - 2] = 1.0
    right[length - 2] = 1.0e-12
    left[length - 1] = 1.0
    right[length - 1] = 1.0e-12
    return left, right


def exact_match(answer, result, atol=None):
    for expected, observed in zip(answer, result, strict=True):
        if expected is None:
            continue
        expected_array = np.asarray(expected)
        observed_array = np.asarray(observed)
        if expected_array.shape != observed_array.shape or not np.array_equal(
            expected_array, observed_array
        ):
            print(
                f"answer_mismatch expected={expected_array.tobytes().hex()} observed={observed_array.tobytes().hex()}",
                flush=True,
            )
            return False
    return True


def main():
    header_dir = os.environ.get("KERNEL_FLOAT_DIR")
    if not header_dir:
        raise SystemExit("KERNEL_FLOAT_DIR is unset; kernel_float.h is not vendored")
    length = 96
    left, right = alternating_pi(length)
    out = np.zeros(1, dtype=np.float64)
    reference_started = time.perf_counter()
    reference = higher_precision_sum(left, right)
    shipped = shipped_sum(left, right)
    reference_seconds = time.perf_counter() - reference_started
    repeats = 20000
    shipped_started = time.perf_counter()
    for _repeat in range(repeats):
        shipped_timed = shipped_sum(left, right)
    shipped_time_ms = (time.perf_counter() - shipped_started) * 1.0e3 / repeats
    if shipped_timed != shipped:
        raise SystemExit("timed compensated sum changed")
    shipped_error = abs(shipped - reference)
    print(f"reference_seconds={reference_seconds}", flush=True)
    print(f"shipped_time_ms={shipped_time_ms}", flush=True)
    print(f"length={length}", flush=True)
    print(f"reference={reference.hex()}", flush=True)
    print(f"shipped={shipped.hex()}", flush=True)
    print(f"shipped_abs_err={shipped_error:.6e}", flush=True)
    answer = [None, None, None, np.array([reference], dtype=np.float64)]
    tune_started = time.perf_counter()
    results = tune_kernel(
        "scheme_ii_product",
        KERNEL.read_text(),
        length,
        [left, right, np.int32(length), out],
        {"VEC_LEN": [1, 2, 4], "block_size_x": [32, 128]},
        lang="CUDA",
        compiler_options=[
            "--std=c++17",
            f"-I{LINALG}",
            f"-I{header_dir}",
        ],
        answer=answer,
        atol=0.0,
        verify=exact_match,
        verbose=True,
        iterations=7,
    )
    tune_seconds = time.perf_counter() - tune_started
    print(f"tune_kernel_seconds={tune_seconds}", flush=True)
    if isinstance(results, tuple):
        results = results[0]
    # tune_kernel raises RuntimeError when a configuration fails its answer check.
    print("answer_check=passed", flush=True)
    passed = [row for row in results if row.get("time") is not None]
    for row in passed:
        print(
            f"config VEC_LEN={row['VEC_LEN']} block_size_x={row['block_size_x']} time_ms={row['time']}",
            flush=True,
        )
    if len(passed) < 2:
        raise SystemExit("tune_kernel returned fewer than two timed configurations")
    selected = min(passed, key=lambda row: row["time"])
    print(
        f"selected VEC_LEN={selected['VEC_LEN']} block_size_x={selected['block_size_x']} time_ms={selected['time']}",
        flush=True,
    )
    print(f"shipped_abs_err={shipped_error:.6e}", flush=True)
    print(f"shipped_time_ms={shipped_time_ms}", flush=True)
    print("scheme_ii_abs_err=0", flush=True)
    print("default_changed=False", flush=True)
    print(
        "reason=pipeline_wall_s: Scheme II is strictly more accurate, but the kernel_float kernel on the Cholesky predict path would move that clock",
        flush=True,
    )


if __name__ == "__main__":
    main()
