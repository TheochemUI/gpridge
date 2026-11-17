# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Measure complete C++ GP fits and predictions through an installed package.

Run in a CPU or GPU allocation, outside the source checkout, for example::

    python -I bench_gp_backend.py --expected-backend cusolver --output gpu.json

The deterministic pair-spring observations are identical across backends.
The JSON retains inputs, predictions and individual timings so differences
in fitted models can be inspected alongside runtime. This is a fixed-data
inference benchmark; complete saddle searches have separate acceptance checks.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import time

import numpy as np


def observations(count, seed=42):
    """Energy and Cartesian gradient of springs between all four atoms."""
    reference = np.array(
        [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.2, 1.1, 0.0], [0.1, 0.3, 1.0]]
    )
    positions = reference + np.random.default_rng(seed).normal(
        scale=0.08, size=(count, 4, 3)
    )
    energies = np.zeros((count, 1))
    gradients = np.zeros_like(positions)
    for i in range(4):
        for j in range(i):
            displacement = positions[:, i] - positions[:, j]
            distance = np.linalg.norm(displacement, axis=1)
            extension = distance - np.linalg.norm(reference[i] - reference[j])
            energies[:, 0] += 0.5 * extension**2
            derivative = extension[:, None] * displacement / distance[:, None]
            gradients[:, i] += derivative
            gradients[:, j] -= derivative
    return positions.reshape(count, 12), energies, gradients.reshape(count, 12)


def timed(function, *args):
    start = time.perf_counter()
    value = function(*args)
    return value, time.perf_counter() - start


def fit(core, parameters, coordinates, energies, gradients):
    configuration = core.AtomsConfiguration()
    configuration.positions = coordinates[:1].copy()
    configuration.is_frozen = np.zeros((1, 4), dtype=np.uint8)
    configuration.id = np.arange(4, dtype=np.uint32).reshape(1, 4)
    configuration.atomic_nrs = np.ones((1, 4), dtype=np.int32)
    configuration.atomic_masses = np.ones(4)
    core.initialize_atoms_config(
        configuration, np.zeros(4, dtype=np.uint32), coordinates[:1].copy(), -1.0, 1
    )
    data = core.Observation()
    data.R, data.E, data.G = coordinates, energies, gradients
    model = core.GaussianProcessRegression()
    model.initialize(parameters, configuration)
    model.set_uncertainty_mode(core.UncertaintyMode.MAP)
    model.set_hssvd_backend(False)
    model.set_hyperparameters(data, configuration)
    model.optimize(data)
    if model.get_hssvd_backend():
        raise RuntimeError("the benchmark requires the Cholesky posterior")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-backend", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if min(*args.sizes, args.threads, args.repetitions) <= 0:
        parser.error("sizes, threads and repetitions must be positive")

    import gpr_optim
    from gpr_optim import _core as core

    backend = core.backend_name().lower()
    if backend != args.expected_backend.lower():
        raise RuntimeError(f"expected {args.expected_backend}, loaded {backend}")
    core.set_linalg_threads(args.threads)
    parameters = gpr_optim.default_gpr_parameters()
    parameters.update(
        optimization_alg="MAP_LBFGS_opt",
        cell_dimensions=np.zeros(9),
        cell_periodic=np.zeros(3, dtype=np.int32),
    )
    coordinates, energies, gradients = observations(max(args.sizes))
    query, _, _ = observations(8, seed=43)
    record = {
        "schema": 1,
        "backend": backend,
        "package_version": gpr_optim.__version__,
        "package_path": str(Path(gpr_optim.__file__).resolve()),
        "python": platform.python_version(),
        "host": platform.node(),
        "threads": args.threads,
        "repetitions": args.repetitions,
        "maximum_optimizer_iterations": parameters["max_iter"],
        "optimizer": parameters["optimization_alg"],
        "uncertainty": "MAP",
        "solver": "cholesky",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "training_inputs_sha256": hashlib.sha256(
            coordinates.tobytes() + energies.tobytes() + gradients.tobytes()
        ).hexdigest(),
        "training": {
            "R": coordinates.tolist(),
            "E": energies.tolist(),
            "G": gradients.tolist(),
        },
        "query": query.tolist(),
        "cells": [],
    }

    def save():
        args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")

    save()
    for count in args.sizes:
        inputs = (
            core,
            parameters,
            coordinates[:count],
            energies[:count],
            gradients[:count],
        )
        warmup, warmup_seconds = timed(fit, *inputs)
        cell = {
            "observations": count,
            "joint_rows": 13 * count,
            "warmup_fit_s": warmup_seconds,
            "warmup_failed_optimizer": bool(warmup.failed_optimizer),
            "runs": [],
        }
        del warmup
        record["cells"].append(cell)
        save()
        for repetition in range(args.repetitions):
            model, fit_seconds = timed(fit, *inputs)
            mean, mean_seconds = timed(model.predict, query)
            variance, variance_seconds = timed(model.predict_variance, query)
            if not all(np.isfinite(x).all() for x in (*mean, *variance)):
                raise RuntimeError("non-finite posterior output")
            run = {
                "repetition": repetition + 1,
                "fit_s": fit_seconds,
                "mean_s": mean_seconds,
                "variance_s": variance_seconds,
                "failed_optimizer": bool(model.failed_optimizer),
                "predicted_energy": np.asarray(mean[0]).tolist(),
                "predicted_gradient": np.asarray(mean[1]).tolist(),
                "energy_variance": np.asarray(variance[0]).tolist(),
                "gradient_variance": np.asarray(variance[1]).tolist(),
                "maximum_resident_kib": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
            }
            cell["runs"].append(run)
            save()
            print(
                json.dumps(
                    {
                        "observations": count,
                        "repetition": repetition + 1,
                        "fit_s": fit_seconds,
                        "mean_s": mean_seconds,
                        "variance_s": variance_seconds,
                        "failed_optimizer": run["failed_optimizer"],
                    }
                ),
                flush=True,
            )
            del model
    record["loaded_device_libraries"] = (
        [
            line
            for line in Path("/proc/self/maps").read_text().splitlines()
            if any(name in line for name in ("libcudart", "libcusolver", "libcublas"))
        ]
        if Path("/proc/self/maps").exists()
        else []
    )
    record["affinity"] = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    )
    save()


if __name__ == "__main__":
    main()
