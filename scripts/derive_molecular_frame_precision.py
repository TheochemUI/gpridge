"""Check translation invariance and the dyadic molecular-frame regression."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import hashlib
import json
from pathlib import Path
import struct

import sympy as sp


def binary32(value):
    return sp.Rational(struct.unpack("f", struct.pack("f", float(value)))[0])


x, y, offset, shift = sp.symbols("x y offset shift", real=True)
assert sp.expand((y - offset) - (x - offset) + shift - (y - x + shift)) == 0
displacement = sp.Symbol("displacement", real=True)
energy = ((13 - (12 + displacement)) - 1) ** 2 / 2
assert sp.diff(energy, displacement, 2) == 1
h = sp.Rational(1, 2**20)
reports = []
for length in (25, 30, 64):
    curvatures = {}
    for frame, centre in (("cell", sp.Rational(length, 2)), ("origin", 0)):
        gradients = []
        for delta in (h, -h):
            first = centre - sp.Rational(1, 2) + delta / 2
            second = centre + sp.Rational(1, 2) - delta / 2
            bond = binary32(binary32(second) - binary32(first))
            gradients.append(binary32(1 - bond))
        curvatures[frame] = (gradients[0] - gradients[1]) / (2 * h)
    assert curvatures == {"cell": 0, "origin": 1}
    reports.append(
        {
            "cell_length": length,
            "curvatures": {k: str(v) for k, v in curvatures.items()},
        }
    )

print(
    json.dumps(
        {
            "status": "verified",
            "sympy_version": sp.__version__,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "exact_relative_vectors": "translation invariant including cell offsets",
            "exact_curvature": 1,
            "displacement": str(h),
            "binary32_checks": reports,
            "scope": "Coordinate rounding of a harmonic bond; not a convergence proof.",
        },
        indent=2,
    )
)
