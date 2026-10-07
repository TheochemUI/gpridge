"""Compare a compiled prediction-product probe with exact rational sums.

Pass the shared library built from proofs/predict_product_probe.cpp.
GPR_KERNEL_FLOAT_LIB selects the device library; all three alternate modes run.
"""

from fractions import Fraction
from ctypes import CDLL, POINTER, c_double, c_int
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor

lib = CDLL(sys.argv[1])
lib.product.argtypes = (POINTER(c_double), POINTER(c_double), c_int, c_int)
lib.product.restype = c_double
lib.prediction_batch.argtypes = (
    POINTER(POINTER(c_double)),
    POINTER(POINTER(c_double)),
    POINTER(c_int),
    c_int,
    c_int,
    POINTER(c_double),
)
lib.prediction_batch.restype = None
rng = random.Random(771)
cases = [
    ([2.0, 4.0], [3.0, 5.0]),
    ([1.0 + 2**-52, -1.0], [1.0 - 2**-52, 1.0]),
    (
        [2.0**1023, -(2.0**1023), 2.0**-537, 2.0**-537],
        [2.0**1023, 2.0**1023, 2.0**-538, 2.0**-538],
    ),
    (
        [1.0, -1.0, math.ldexp(1 + 2**-52, -119), -(2**-119), 2**-223, 2**-300],
        [1.0, 1.0, 1 - 2**-52, 1.0, 1.0, 1.0],
    ),
]
for residual in (1, 128):
    a = [0.0] * 257
    a[0] = 2**54
    a[residual] = 1.0
    a[256] = -(2**54)
    cases.append((a, [1.0] * 257))
for n in (1, 2, 3, 8, 64, 96, 127, 128, 129, 257):
    for spread in (30, 500, 1000):
        a = [
            math.ldexp(rng.uniform(-1, 1), rng.randint(-spread, spread))
            for _ in range(n)
        ]
        b = [
            math.ldexp(rng.uniform(-1, 1), rng.randint(-spread, spread))
            for _ in range(n)
        ]
        cases.append((a, b))
for n in (3, 8, 64, 96, 128, 257):
    a = []
    b = []
    for _ in range(n // 2):
        x = math.ldexp(rng.uniform(-1, 1), rng.randint(-1000, 1000))
        y = math.ldexp(rng.uniform(-1, 1), rng.randint(-1000, 1000))
        a.extend((x, -x))
        b.extend((y, y))
    a.append(2**-1074)
    b.append(1.0)
    cases.append((a, b))


def expected_product(case):
    a, b = case
    exact = sum((Fraction(x) * Fraction(y) for x, y in zip(a, b)), Fraction(0))
    try:
        return float(exact)
    except OverflowError:
        return math.inf if exact > 0 else -math.inf


def check(case, mode):
    a, b = case
    n = len(a)
    expected = expected_product(case)
    observed = lib.product((c_double * n)(*a), (c_double * n)(*b), n, mode)
    assert observed == expected, (mode, n, expected.hex(), observed.hex())
    return 1


def check_batch(batch, mode):
    left = [(c_double * len(a))(*a) for a, _ in batch]
    right = [(c_double * len(b))(*b) for _, b in batch]
    count = len(batch)
    array = POINTER(c_double) * count
    lengths = (c_int * count)(*(len(a) for a, _ in batch))
    values = (c_double * count)()
    lib.prediction_batch(array(*left), array(*right), lengths, count, mode, values)
    for case, observed in zip(batch, values):
        expected = expected_product(case)
        assert observed == expected, (
            mode,
            len(case[0]),
            expected.hex(),
            observed.hex(),
        )
    return count


# Parallel first calls exercise thread-safe loading of the GPU launcher.
with ThreadPoolExecutor(max_workers=4) as executor:
    assert list(executor.map(lambda _: check(cases[0], 3), range(4))) == [1] * 4
for mode in (1, 2, 3):
    for case in cases:
        check(case, mode)
    print("mode", mode, "exact rational comparisons", len(cases), "passed", flush=True)
    batch = [([], [])] + cases + [([], [])]
    assert check_batch(batch, mode) == len(batch)
    print(
        "mode", mode, "batched rational comparisons", len(batch), "passed", flush=True
    )

with ThreadPoolExecutor(max_workers=4) as executor:
    assert (
        list(executor.map(lambda _: check_batch(cases, 3), range(4)))
        == [len(cases)] * 4
    )
