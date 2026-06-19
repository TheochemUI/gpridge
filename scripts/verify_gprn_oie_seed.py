#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# ///
"""Verify gprn GP-OIE initial-design call accounting."""

from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path


def _frame(x3: float) -> str:
    return (
        "Seed check header line 1\n"
        "Seed check header line 2\n"
        "20.000000   20.000000   20.000000\n"
        "90.000000   90.000000   90.000000\n"
        "header3\n"
        "header4\n"
        "1\n"
        "3\n"
        "20.180\n"
        "Ne\n"
        "Coordinates of Component 1\n"
        "10.0000000 10.0000000 10.0000000 0 0\n"
        "12.0000000 10.0000000 10.0000000 0 1\n"
        f"{x3:.7f} 10.0000000 10.0000000 0 2\n"
    )


def _oracle_breakdown(stdout: str) -> tuple[int, int, int, int]:
    match = re.search(
        r"Oracle calls \(to convergence\): (\d+)"
        r"\s+\(endpoints=(\d+), initial=(\d+), outer=(\d+),",
        stdout,
    )
    if match is None:
        raise AssertionError(stdout)
    return tuple(int(value) for value in match.groups())


def _run(gprn: Path, tmp: Path, extra: list[str]) -> tuple[int, int, int, int]:
    tmp.mkdir(parents=True, exist_ok=True)
    reactant = tmp / "reactant.con"
    product = tmp / "product.con"
    reactant.write_text(_frame(14.0), encoding="utf-8")
    product.write_text(_frame(14.5), encoding="utf-8")
    proc = subprocess.run(
        [
            str(gprn),
            "--reactant",
            str(reactant),
            "--product",
            str(product),
            "--nimages",
            "5",
            "--potential",
            "lj",
            "--nebmode",
            "gp_oie",
            "--uncertainty-mode",
            "map",
            "--max-iterations",
            "0",
            "--output",
            str(tmp / "out.h5"),
            *extra,
        ],
        cwd=tmp,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode not in (0, 2):
        raise AssertionError(
            f"gprn failed rc={proc.returncode}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return _oracle_breakdown(proc.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gprn-bin", type=Path, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="gprn-oie-seed-") as tmp_name:
        tmp = Path(tmp_name)
        default = _run(args.gprn_bin, tmp / "default", [])
        seeded = _run(args.gprn_bin, tmp / "seeded",
                      ["--seed-full-chain", "true"])

    if default != (2, 2, 0, 0):
        raise AssertionError(f"default GP-OIE call breakdown {default}")
    if seeded != (7, 2, 5, 0):
        raise AssertionError(f"seeded GP-OIE call breakdown {seeded}")
    print("gprn GP-OIE seed call accounting ok")


if __name__ == "__main__":
    main()
