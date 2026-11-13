#!/usr/bin/env python3
"""Benchmark gpr_optim vs catlearn on GP training + prediction.

Measures wall time for:
1. GP training (hyperparameter optimization)
2. GP prediction (energy + gradient at test points)
3. GP variance prediction

Uses the same harmonic potential test system for both.
Run on the build host: pixi run -e python python scripts/benchmark_comparison.py
"""

import sys
import time
import json
import numpy as np


# Generate test data: harmonic potential E = 0.5*k*(r-r0)^2
def make_data(n_obs, n_atoms=2):
    """Generate n_obs observations of a harmonic 2-atom system."""
    np.random.seed(42)
    positions = []
    energies = []
    gradients = []
    r0 = 2.0
    k = 1.0
    for i in range(n_obs):
        d = 1.5 + 1.0 * i / max(n_obs - 1, 1)
        pos = np.zeros(3 * n_atoms)
        pos[3] = d  # second atom at (d, 0, 0)
        r = d
        E = 0.5 * k * (r - r0) ** 2
        G = np.zeros(3 * n_atoms)
        G[3] = k * (r - r0)  # dE/dx for atom 1
        positions.append(pos)
        energies.append(E)
        gradients.append(G)
    return np.array(positions), np.array(energies), np.array(gradients)


def benchmark_catlearn(X, Y, n_test=5, n_repeat=3):
    """Benchmark catlearn GP training + prediction."""
    sys.path.insert(0, __import__("os").environ.get("CATLEARN_PATH", "dtu_catlearn"))
    from catlearn.regression.gp.models.gp import GaussianProcess
    from catlearn.regression.gp.models.tp import TProcess
    from catlearn.regression.gp.kernel.se import SE

    X_test = X[:n_test].copy()
    results = {}

    for model_cls, label in [
        (GaussianProcess, "catlearn_GP"),
        (TProcess, "catlearn_TP"),
    ]:
        train_times = []
        predict_times = []

        for rep in range(n_repeat):
            kernel = SE(use_derivatives=False)
            hp = {"length": np.array([1.0]), "noise": np.array([-5.0])}
            model = model_cls(kernel=kernel, hp=hp)

            t0 = time.perf_counter()
            model.train(X, Y.reshape(-1, 1))
            train_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            model.predict(X_test)
            model.predict_variance(X_test)
            predict_times.append(time.perf_counter() - t0)

        results[label] = {
            "train_mean_ms": np.mean(train_times) * 1000,
            "train_std_ms": np.std(train_times) * 1000,
            "predict_mean_ms": np.mean(predict_times) * 1000,
            "predict_std_ms": np.std(predict_times) * 1000,
        }
        print(
            f"{label}: train={results[label]['train_mean_ms']:.1f}ms, "
            f"predict={results[label]['predict_mean_ms']:.1f}ms"
        )

    return results


def benchmark_gpr_optim(X, Y, G, n_test=5, n_repeat=3):
    """Benchmark gpr_optim GP training + prediction."""
    try:
        import gpr_optim
    except ImportError:
        print("gpr_optim not available (needs compiled bindings)")
        return {}

    n_obs, n_coords = X.shape
    n_atoms = n_coords // 3

    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = X[0:1].astype(np.float64)
    cfg.is_frozen = np.zeros((1, n_atoms), dtype=np.uint8)
    cfg.id = np.arange(n_atoms, dtype=np.uint32).reshape(1, -1)
    cfg.atomic_nrs = np.ones((1, n_atoms), dtype=np.int32)
    atom_types = np.zeros(n_atoms, dtype=np.uint32)
    gpr_optim.initialize_atoms_config(cfg, atom_types, X[0].copy(), -1.0, 1)

    obs = gpr_optim.Observation()
    obs.R = X.astype(np.float64)
    obs.E = Y.reshape(-1, 1).astype(np.float64)
    obs.G = G.astype(np.float64)

    params = gpr_optim.default_gpr_parameters()
    params["sigma2"] = 1e-5
    params["jitter_sigma2"] = 1e-4
    params["magnSigma2"] = 1.0
    params["max_iter"] = 100
    params["report_level"] = 0

    results = {}
    X_test = X[:n_test].copy()

    for label in ["gpr_optim_GP"]:
        train_times = []
        predict_times = []

        for rep in range(n_repeat):
            gp = gpr_optim.GaussianProcessRegression()
            gp.initialize(params, cfg)
            gp.set_hyperparameters(obs, cfg)

            t0 = time.perf_counter()
            gp.optimize(obs)
            train_times.append(time.perf_counter() - t0)

            query = gpr_optim.Observation()
            query.R = X_test.astype(np.float64)
            query.E = np.zeros((n_test, 1), dtype=np.float64)
            query.G = np.zeros((n_test, n_coords), dtype=np.float64)

            t0 = time.perf_counter()
            gp.calculate_potential(query)
            gp.calculate_variance(query)
            predict_times.append(time.perf_counter() - t0)

        results[label] = {
            "train_mean_ms": np.mean(train_times) * 1000,
            "train_std_ms": np.std(train_times) * 1000,
            "predict_mean_ms": np.mean(predict_times) * 1000,
            "predict_std_ms": np.std(predict_times) * 1000,
        }
        print(
            f"{label}: train={results[label]['train_mean_ms']:.1f}ms, "
            f"predict={results[label]['predict_mean_ms']:.1f}ms"
        )

    return results


if __name__ == "__main__":
    for n_obs in [5, 10, 20, 40]:
        print(f"\n=== {n_obs} observations ===")
        X, Y, G = make_data(n_obs)

        catlearn_results = benchmark_catlearn(X, Y)
        gpr_results = benchmark_gpr_optim(X, Y, G)

        all_results = {**catlearn_results, **gpr_results}
        with open(f"bench_n{n_obs}.json", "w") as f:
            json.dump(all_results, f, indent=2)
