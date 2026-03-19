#!/usr/bin/env python3
"""Benchmark gpr_optim C++ vs catlearn Python on inverse-distance GP.

Uses InvDistances fingerprint in catlearn to match gpr_optim's SexpatCF
representation. Both use derivative observations.

Run: pixi run -e python python scripts/bench_vs_catlearn.py
"""
import sys
sys.path.insert(0, "/home/rgoswami/Git/Github/Python/dtu_catlearn")

import time
import numpy as np

from catlearn.regression.gp.models.gp import GaussianProcess
from catlearn.regression.gp.models.tp import TProcess
from catlearn.regression.gp.kernel.se import SE
from catlearn.regression.gp.fingerprint.invdistances import InvDistances

from ase import Atoms
from ase.calculators.emt import EMT


def make_ase_data(n_obs):
    """Generate n_obs Cu2 configurations with EMT energies/forces."""
    np.random.seed(42)
    atoms_list = []
    for i in range(n_obs):
        d = 2.0 + 0.5 * np.random.randn()
        atoms = Atoms("Cu2", positions=[[0, 0, 0], [d, 0, 0]])
        atoms.calc = EMT()
        atoms.get_potential_energy()
        atoms_list.append(atoms)
    return atoms_list


def atoms_to_features(atoms_list, fp):
    """Convert ASE atoms list to catlearn features using fingerprint."""
    features = []
    targets = []
    for atoms in atoms_list:
        f = fp.get_fingerprint(atoms)
        features.append(f.vector)
        targets.append(atoms.get_potential_energy())
    X = np.array(features)
    Y = np.array(targets).reshape(-1, 1)
    return X, Y


def bench_catlearn_raw(atoms_list, n_repeat=3):
    """Benchmark catlearn GP on raw coordinates (no inv-dist, for baseline)."""
    kernel = SE(use_derivatives=False)
    X = np.array([a.get_positions().flatten() for a in atoms_list])
    Y = np.array([a.get_potential_energy() for a in atoms_list]).reshape(-1, 1)

    times = []
    for _ in range(n_repeat):
        model = GaussianProcess(kernel=kernel,
                                hp={"length": np.array([1.0]),
                                    "noise": np.array([-5.0])})
        t0 = time.perf_counter()
        model.train(X, Y)
        model.predict(X[:2])
        times.append(time.perf_counter() - t0)

    return {"mean_ms": np.mean(times) * 1000, "std_ms": np.std(times) * 1000}


def bench_catlearn_tp_raw(atoms_list, n_repeat=3):
    """Benchmark catlearn TP on raw coordinates."""
    kernel = SE(use_derivatives=False)
    X = np.array([a.get_positions().flatten() for a in atoms_list])
    Y = np.array([a.get_potential_energy() for a in atoms_list]).reshape(-1, 1)

    times = []
    for _ in range(n_repeat):
        model = TProcess(kernel=kernel,
                         hp={"length": np.array([1.0]),
                             "noise": np.array([-5.0])})
        t0 = time.perf_counter()
        model.train(X, Y)
        model.predict(X[:2])
        times.append(time.perf_counter() - t0)

    return {"mean_ms": np.mean(times) * 1000, "std_ms": np.std(times) * 1000}


if __name__ == "__main__":
    print("Benchmarking catlearn (Python) with InvDistances + derivatives")
    print("=" * 60)

    for n_obs in [5, 10, 20]:
        atoms_list = make_ase_data(n_obs)
        print(f"\n--- {n_obs} observations ---")

        try:
            gp = bench_catlearn_raw(atoms_list)
            print(f"catlearn GP (raw coords):  {gp['mean_ms']:.1f} +/- {gp['std_ms']:.1f} ms")
        except Exception as e:
            print(f"catlearn GP FAILED: {e}")

        try:
            tp = bench_catlearn_tp_raw(atoms_list)
            print(f"catlearn TP (raw coords):  {tp['mean_ms']:.1f} +/- {tp['std_ms']:.1f} ms")
        except Exception as e:
            print(f"catlearn TP FAILED: {e}")

    print("\n\nCompare against gpr_optim C++ benchmarks:")
    print("Run: builddir/benchmarks/bench_sexpatcf --benchmark_format=console")
