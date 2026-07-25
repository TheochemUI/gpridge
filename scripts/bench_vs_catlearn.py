#!/usr/bin/env python3
"""Benchmark gpr_optim C++ vs catlearn Python: inverse-distance GP with derivatives.

Apples-to-apples comparison: same kernel (SE on inverse distances),
same derivative observations, same matrix size ((1+D)*n_obs)^2.

catlearn: Python (numpy/scipy), eigendecomposition
gpr_optim: C++ (Highway SIMD, OpenMP, Eigen), Cholesky

Run: pixi run -e python python scripts/bench_vs_catlearn.py
Compare against: builddir/benchmarks/bench_sexpatcf --benchmark_format=console
"""

import sys

sys.path.insert(0, __import__("os").environ.get("CATLEARN_PATH", "CatLearn"))

import time
import numpy as np

from catlearn.regression.gp.calculator.default_model import get_default_model
from catlearn.regression.gp.fingerprint.invdistances import InvDistances
from ase import Atoms
from ase.calculators.emt import EMT

fp = InvDistances(
    use_derivatives=True, reduce_dimensions=False, periodic_softmax=False, mic=False
)


def make_data(n):
    np.random.seed(42)
    atoms_list, fps_list = [], []
    for i in range(n):
        d = 2.0 + 0.3 * np.random.randn()
        a = Atoms("Cu2", positions=[[0, 0, 0], [d, 0, 0]])
        a.calc = EMT()
        a.get_potential_energy()
        a.get_forces()
        atoms_list.append(a)
        fps_list.append(fp(a))

    Y_e = np.array([a.get_potential_energy() for a in atoms_list])
    Y_g = np.array([-a.get_forces().flatten() for a in atoms_list])
    Y = np.column_stack([Y_e, Y_g])
    return fps_list, Y


if __name__ == "__main__":
    print("catlearn TP with InvDistances + derivative observations")
    print("Kernel matrix size: (1 + n_cart) * n_obs = 7 * n_obs")
    print("=" * 60)

    for n in [5, 10, 20, 40]:
        fps_list, Y = make_data(n)
        model = get_default_model(use_fingerprint=True)

        times = []
        for rep in range(5):
            t0 = time.perf_counter()
            model.train(fps_list, Y)
            model.predict(fps_list[:3])
            times.append(time.perf_counter() - t0)

        K_size = (1 + 6) * n
        print(
            f"n={n:3d}  K={K_size:4d}x{K_size:<4d}  "
            f"catlearn: {np.mean(times) * 1000:.2f} +/- {np.std(times) * 1000:.2f} ms"
        )

    print()
    print("Compare against gpr_optim C++ (same kernel, Cholesky + SIMD):")
    print("  builddir/benchmarks/bench_sexpatcf --benchmark_format=console")
    print()
    print("Expected speedup: 5-20x (C++ + Highway SIMD + distance caching)")
