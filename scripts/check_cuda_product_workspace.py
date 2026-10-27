"""Check repeated and concurrent CUDA products against exact rational sums.

Pass the product library and --runtime with its CUDA runtime library.
Use --devices 2 in an allocation with two visible devices to exercise switching.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from ctypes import CDLL, POINTER, byref, c_double, c_int
from fractions import Fraction
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--devices", type=int, default=1)
    args = parser.parse_args()
    if args.devices < 1:
        parser.error("--devices must be positive")
    runtime = CDLL(str(args.runtime.resolve()))
    runtime.cudaGetDeviceCount.argtypes = (POINTER(c_int),)
    runtime.cudaGetDeviceCount.restype = c_int
    runtime.cudaGetDevice.argtypes = (POINTER(c_int),)
    runtime.cudaGetDevice.restype = c_int
    runtime.cudaSetDevice.argtypes = (c_int,)
    runtime.cudaSetDevice.restype = c_int
    available = c_int()
    assert runtime.cudaGetDeviceCount(byref(available)) == 0
    assert available.value >= args.devices, (available.value, args.devices)

    library = CDLL(str(args.library.resolve()))
    batch = library.scheme_ii_products_launch_v1
    batch.argtypes = (
        POINTER(POINTER(c_double)),
        POINTER(POINTER(c_double)),
        POINTER(c_int),
        c_int,
        POINTER(c_double),
    )
    batch.restype = c_int
    scalar = library.scheme_ii_product_launch_v2
    scalar.argtypes = (POINTER(c_double), POINTER(c_double), c_int, POINTER(c_double))
    scalar.restype = c_int

    sentinel = -9876.5
    value = c_double(sentinel)
    one = (c_double * 1)(1)
    pointer = POINTER(c_double) * 2
    pointers = pointer(one, one)
    nulls = pointer(None, None)
    assert batch(None, None, None, 0, None) == 0
    for lengths, left, right, count in (
        ((c_int * 2)(-1, 0), pointers, pointers, 1),
        ((c_int * 2)(1, 0), nulls, pointers, 1),
        ((c_int * 2)(1, 0), pointers, nulls, 1),
        ((c_int * 2)(2**31 - 1, 1), pointers, pointers, 2),
        ((c_int * 2)(1, 0), pointers, pointers, -1),
    ):
        output = (c_double * 2)(sentinel, sentinel)
        assert batch(left, right, lengths, count, output) != 0
        assert list(output) == [sentinel, sentinel]
    assert scalar(None, one, 1, byref(value)) != 0
    assert value.value == sentinel

    def exercise(worker):
        # Reusing the same addresses with changing contents challenges stale
        # operands as well as shrinking, growing and empty logical batches.
        rows = 29
        capacity = 1024
        left = [(c_double * capacity)() for _ in range(rows)]
        right = [(c_double * capacity)() for _ in range(rows)]
        array = POINTER(c_double) * rows
        lp, rp = array(*left), array(*right)
        phases = ((2, 3), (17, 127), (3, 1), (29, 1024), (1, 257), (17, 0), (2, 129))
        checked = 0
        devices = list(range(args.devices)) + [0]
        for device in devices:
            assert runtime.cudaSetDevice(device) == 0
            for phase, (count, length) in enumerate(phases):
                lengths = (c_int * count)(
                    *(max(0, length - row % 3) for row in range(count))
                )
                expected = []
                for row, size in enumerate(lengths):
                    for column in range(size):
                        left[row][column] = (
                            2.0**54,
                            0.125 * (worker + phase + row + 1),
                            -(2.0**54),
                        )[column % 3]
                        right[row][column] = 1 + (column % 7) * 2.0**-32
                    expected.append(
                        float(
                            sum(
                                (
                                    Fraction(left[row][column])
                                    * Fraction(right[row][column])
                                    for column in range(size)
                                ),
                                Fraction(0),
                            )
                        )
                    )
                output = (c_double * (count + 1))(*([sentinel] * (count + 1)))
                assert batch(lp, rp, lengths, count, output) == 0
                assert list(output)[:count] == expected, (worker, device, phase)
                assert output[count] == sentinel
                for row in (0, count - 1):
                    value = c_double(sentinel)
                    assert (
                        scalar(left[row], right[row], lengths[row], byref(value)) == 0
                    )
                    assert value.value == expected[row], (worker, device, phase, row)
                    checked += 1
                current = c_int(-1)
                assert runtime.cudaGetDevice(byref(current)) == 0
                assert current.value == device
                checked += count
        return checked

    checked = exercise(0)
    with ThreadPoolExecutor(max_workers=4) as pool:
        checked += sum(pool.map(exercise, range(1, 5)))
    print(
        json.dumps(
            {
                "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
                "devices": args.devices,
                "threads": 4,
                "exact_products": checked,
                "invalid_requests_preserve_output": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
