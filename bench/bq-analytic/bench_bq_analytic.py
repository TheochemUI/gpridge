#!/usr/bin/env python3
"""Workloads of bench/bq-analytic-spec.md through the Python binding.

Usage: bench_bq_analytic.py ARM SEED [--sizes N,N,...]
Prints one JSON line per (arm, size) with the median and all repeat times in
seconds and the posterior mean and variance, so the spec's arithmetic gate can
compare arms. The process must run serial (OMP_NUM_THREADS=1) and be started
fresh per seed.
"""

import argparse
import json
import math
import time

import numpy as np

import gpr_optim as gp

REPEATS = 7


def derivative_workload(rng, n_points, with_slopes):
    x = rng.uniform(0.05, 0.95, size=(n_points, 3))
    f = lambda p: np.sin(p[:, 0]) * np.cos(p[:, 1]) + 0.3 * p[:, 2]
    df = lambda p: np.cos(p[:, 0]) * np.cos(p[:, 1])
    if not with_slopes:
        return x, None, f(x), None
    xs = np.vstack([x, x])
    directions = np.zeros_like(xs)
    directions[n_points:, 0] = 1.0
    y = np.concatenate([f(x), df(x)])
    noise = np.concatenate([np.zeros(n_points), np.full(n_points, 1e-12)])
    return xs, directions, y, noise


def run_derivative(rng, n_points, with_slopes):
    x, dirs, y, noise = derivative_workload(rng, n_points, with_slopes)
    call = lambda: gp.bq_derivative_integrate(
        gp.BQKernel.SE,
        gp.BQMeasure.LebesgueBox,
        np.full(3, 0.8),
        1.0,
        np.zeros(3),
        np.ones(3),
        x,
        y,
        directions=dirs,
        noise_var=noise,
    )
    return call


def run_symmetric(rng, n_generators):
    generators = rng.uniform(0.0, 1.5, size=(n_generators, 3))
    generators[0] = 0.0
    nodes, _ = gp.bq_symmetric_nodes(generators)
    values = np.exp(-np.sum(nodes**2, axis=1))
    return lambda: gp.bq_symmetric_integrate(
        gp.BQKernel.SE,
        gp.BQMeasure.LebesgueBox,
        np.full(3, 0.9),
        1.0,
        np.full(3, -2.0),
        np.full(3, 2.0),
        generators,
        values,
        constant_basis=True,
    )


def run_lattice(rng, n_points):
    dims = 6
    shape = np.full(dims, 0.5)
    z = gp.bq_lattice_generating_vector(n_points, 2, shape)
    shift = rng.uniform(size=dims)
    t = np.mod(np.arange(n_points)[:, None] * np.array(z)[None, :] / n_points + shift, 1.0)
    values = 1.0 + 0.3 * np.sum(np.cos(2 * np.pi * t) / np.arange(1, dims + 1), axis=1)
    return lambda: gp.bq_lattice_integrate(
        z, 2, shape, 1.0, values, shift=shift, noise_variance=1e-10
    )


def run_mixture(_rng, size):
    return lambda: gp.bq_matern_mixture_rule(1.5 + (size % 2), 10.0 ** -(6 + size % 6))


ARMS = {
    "derivative_values": lambda rng, n: run_derivative(rng, n, False),
    "derivative_slopes": lambda rng, n: run_derivative(rng, n, True),
    "symmetric": run_symmetric,
    "lattice": run_lattice,
    "mixture": run_mixture,
}
DEFAULT_SIZES = {
    "derivative_values": [64, 128, 256],
    "derivative_slopes": [32, 64, 128],
    "symmetric": [4, 8, 16],
    "lattice": [1021, 4093, 16381],
    "mixture": [0, 1, 2, 3],
}


def summary(result):
    if isinstance(result, dict):
        return result.get("mean"), result.get("variance")
    if isinstance(result, tuple):
        return float(result[0]), float(result[1])
    return None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=sorted(ARMS))
    parser.add_argument("seed", type=int)
    parser.add_argument("--sizes", default=None)
    args = parser.parse_args()
    sizes = (
        [int(s) for s in args.sizes.split(",")]
        if args.sizes
        else DEFAULT_SIZES[args.arm]
    )
    for size in sizes:
        rng = np.random.default_rng(args.seed)
        call = ARMS[args.arm](rng, size)
        times = []
        result = None
        for _ in range(REPEATS):
            start = time.perf_counter()
            result = call()
            times.append(time.perf_counter() - start)
        mean, variance = summary(result)
        print(
            json.dumps(
                {
                    "arm": args.arm,
                    "seed": args.seed,
                    "size": size,
                    "median_s": sorted(times)[len(times) // 2],
                    "times_s": times,
                    "mean": mean,
                    "variance": variance,
                    "finite": all(
                        v is None or math.isfinite(v) for v in (mean, variance)
                    ),
                }
            )
        )


if __name__ == "__main__":
    main()
