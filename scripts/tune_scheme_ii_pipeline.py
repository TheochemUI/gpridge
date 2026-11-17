#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Tune production Scheme II CUDA launches through Kernel Tuner's C backend.

Run on an allocated GPU with a matching, built Scheme II CUDA provider and
host library. See docs/orgmode/howto/gpu.org for the build and run commands.
The script records every configuration and never changes runtime defaults.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from kernel_tuner import tune_kernel


def exact_match(answer, result, atol=None):
    for expected, observed in zip(answer, result, strict=True):
        if expected is None:
            continue
        if expected.shape != observed.shape or not np.isfinite(observed).all():
            return False
        if expected.tobytes(order="F") != observed.tobytes(order="F"):
            return False
    return True


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-library", type=Path, required=True)
    parser.add_argument("--provider-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--iterations", type=int, default=15)
    args = parser.parse_args()
    if args.iterations < 7:
        parser.error("at least seven iterations are required")
    root = args.source_root.resolve()
    host_library = args.host_library.resolve(strict=True)
    providers = args.provider_directory.resolve(strict=True)
    os.environ["GPR_SCHEME2_CUDA_VARIANTS"] = str(providers)
    variant_hashes = {
        f"c{column}_r{reconstruction}": digest(
            providers / f"libgpr_scheme2_cuda_c{column}_r{reconstruction}.so"
        )
        for column in [64, 128, 256, 512]
        for reconstruction in [64, 128, 256, 512]
    }
    source = root / "scripts/scheme_ii_pipeline_host.cpp"
    reference_library = ctypes.CDLL(str(host_library))
    reference = reference_library.gpr_scheme2_reference
    pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
    reference.argtypes = [
        pointer,
        pointer,
        pointer,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    reference.restype = ctypes.c_int
    options = [
        "-O3",
        "-std=c++20",
        "-ffp-contract=off",
        f"-I{root}",
        str(host_library),
        "-ldl",
        "-pthread",
    ]
    document = {
        "schema": 1,
        "kernel_tuner_version": importlib.metadata.version("kernel_tuner"),
        "python": platform.python_version(),
        "device": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version,memory.total",
                "--format=csv",
            ],
            text=True,
        ),
        "source_sha256": {
            str(p.relative_to(root)): digest(p)
            for p in [
                source,
                root / "gpr/linalg/schemeii/SchemeII.cpp",
                root / "gpr/linalg/schemeii/SchemeII.h",
                root / "gpr/linalg/schemeii/CudaEngine.cu",
            ]
        },
        "host_library_sha256": digest(host_library),
        "provider_sha256": variant_hashes,
        "compiler": subprocess.check_output(["g++", "--version"], text=True),
        "compiler_options": options,
        "seed": 7,
        "cpu_threads": 1,
        "iterations": args.iterations,
        "warmup_calls_per_sample": 5,
        "objective": "host product wall time in milliseconds including preparation and transfers",
        "acceptance": "finite output with exactly the CPU Scheme II reference bits",
        "cells": [],
    }
    generator = np.random.default_rng(7)
    for m, k, n in [
        (512, 512, 512),
        (1024, 1024, 1024),
        (128, 4096, 128),
        (513, 257, 127),
    ]:
        a = np.asfortranarray(generator.uniform(-0.5, 0.5, (m, k)))
        b = np.asfortranarray(generator.uniform(-0.5, 0.5, (k, n)))
        expected = np.empty((m, n), dtype=np.float64, order="F")
        start = time.perf_counter()
        if reference(a, b, expected, m, k, n) != 0:
            raise RuntimeError("CPU Scheme II reference failed")
        reference_seconds = time.perf_counter() - start
        output = np.empty_like(expected)
        arguments = [a, b, expected, output, np.int32(m), np.int32(k), np.int32(n)]
        answers = [None, None, None, expected, None, None, None]
        started = time.perf_counter()
        results, environment = tune_kernel(
            "gpr_scheme2_pipeline",
            source.read_text(),
            (m, n),
            arguments,
            {
                "CUDA_COLUMN_THREADS": [64, 128, 256, 512],
                "CUDA_RECON_THREADS": [64, 128, 256, 512],
            },
            lang="C",
            compiler="g++",
            compiler_options=options,
            answer=answers,
            verify=exact_match,
            atol=0.0,
            iterations=args.iterations,
            verbose=True,
        )
        if len(results) != 16 or not all(
            isinstance(r.get("time"), (float, int))
            and np.isfinite(r["time"])
            and r["time"] > 0
            for r in results
        ):
            raise RuntimeError("Every launch configuration must execute and pass")
        document["cells"].append(
            {
                "m": m,
                "k": k,
                "n": n,
                "reference_seconds": reference_seconds,
                "tuning_wall_seconds": time.perf_counter() - started,
                "input_sha256": [
                    hashlib.sha256(x.tobytes(order="F")).hexdigest() for x in (a, b)
                ],
                "reference_sha256": hashlib.sha256(
                    expected.tobytes(order="F")
                ).hexdigest(),
                "results": results,
                "environment": environment,
            }
        )
        args.output.write_text(json.dumps(document, indent=2, default=str) + "\n")
    print("ALL_PIPELINE_CONFIGURATIONS_MATCH_CPU_BITS")


if __name__ == "__main__":
    main()
