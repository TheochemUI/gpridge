"""The published argv is not rewritten except for the executable path."""

import json
from pathlib import Path

from published_argv import gpridge_vector


def test_gpridge_flags_are_unchanged():
    recorded = [
        "srun",
        "--ntasks=4",
        "--cpus-per-task=2",
        "/opt/runtime/gprn",
        "--nimages",
        "18",
        "--seed-full-chain",
        "true",
        "--max-wall-seconds",
        "899.0658237099997",
        "--converged-force",
        "0.1",
        "--potential",
        "uma",
        "--model",
        "/data/uma/birkholz_fr/11_grignard.pt2",
        "--task-name",
        "omol",
        "--device",
        "cpu",
        "--seed",
        "42",
        "--linalg-threads",
        "2",
        "--kernel-threads",
        "1",
        "--linalg-mode",
        "library",
    ]
    vector = gpridge_vector(recorded, Path("/build/gprn"))
    assert vector[0] == "/build/gprn"
    assert vector[1:] == recorded[4:]
    assert "--oracle-path" not in vector


def test_real_grignard_band_vector_keeps_published_flags():
    path = Path("/tmp/spectral-data/argv/grignard-band.json")
    if not path.is_file():
        return
    recorded = json.loads(path.read_text())
    vector = gpridge_vector(recorded, Path("/build/gprn"))
    assert vector[0] == "/build/gprn"

    def value(flag: str) -> str:
        return vector[vector.index(flag) + 1]

    assert value("--nimages") == "18"
    assert value("--seed-full-chain") == "true"
    assert value("--seed") == "42"
    assert value("--converged-force") == "0.1"
    assert value("--max-wall-seconds") == "899.0658237099997"
    assert "--oracle-path" not in vector
    assert value("--model").endswith("uma/birkholz_fr/11_grignard.pt2")
