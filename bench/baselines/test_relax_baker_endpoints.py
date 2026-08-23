#!/usr/bin/env python3
"""Self-check for the endpoint relaxer's basin test.

Run: python3 test_relax_baker_endpoints.py

The RMSD decides whether a relaxed endpoint is a refinement of the pinned
one or a different structure, so it has to be blind to rigid-body motion
and sensitive to internal rearrangement. Both directions are checked.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from relax_baker_endpoints_uma import kabsch_rmsd  # noqa: E402


def main() -> int:
    rng = np.random.default_rng(0)
    p = rng.normal(size=(9, 3))

    assert kabsch_rmsd(p, p) < 1e-12, "identical geometries"

    # Translation is not a change of structure.
    assert kabsch_rmsd(p, p + np.array([3.0, -1.5, 0.25])) < 1e-12, "translation"

    # Nor is rotation. Build a proper rotation from a QR factorisation.
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    assert kabsch_rmsd(p, p @ q.T) < 1e-10, "rotation"
    assert kabsch_rmsd(p, (p @ q.T) + np.array([1.0, 2.0, 3.0])) < 1e-10, "both"

    # Moving one atom is a change of structure and must show up.
    moved = p.copy()
    moved[3] += np.array([0.9, 0.0, 0.0])
    got = kabsch_rmsd(p, moved)
    assert got > 0.1, f"internal displacement should register, got {got}"

    # A reflection is a different molecule at a chiral centre, so it must
    # not be absorbed as though it were a rotation.
    reflected = p * np.array([1.0, 1.0, -1.0])
    assert kabsch_rmsd(p, reflected) > 1e-6, "reflection is not a rotation"

    # Scale: a 0.9 A displacement of one atom in nine is about 0.3 A RMSD,
    # which is why the default basin threshold sits there.
    assert 0.2 < got < 0.4, f"expected ~0.3 A for this displacement, got {got}"

    try:
        from rgmin_lbfgs import minimize
        import os

        if os.environ.get("RGMIN_LIBRARY") or os.environ.get("GPR_TEST_DEST_LBFGS"):
            x = np.array([3.0, -4.0])

            def bowl(w):
                return float((w ** 2).sum()), 2.0 * w

            minimize(x, bowl, maxiter=50, gtol=1e-10)
            assert abs(x[0]) < 1e-5 and abs(x[1]) < 1e-5, x
    except OSError:
        pass

    print("relax endpoint self-check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
