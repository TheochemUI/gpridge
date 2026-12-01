"""The UMA package checker resolves every archived cell's elements."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import readcon
from ase.data import atomic_numbers, chemical_symbols

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "determinism"))

import check_package  # noqa: E402


def _cells() -> list[str]:
    cells = []
    for line in (ROOT / "bench" / "determinism" / "cells.txt").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            cells.append(line)
    return cells


def _listed_elements() -> list[tuple[str, list[str]]]:
    rows = []
    for line in (
        (ROOT / "bench" / "determinism" / "cell_elements.txt").read_text().splitlines()
    ):
        cell, *symbols = line.split()
        rows.append((cell, symbols))
    return rows


def _write_con(path: Path, symbols: list[str]) -> None:
    atoms = [
        readcon.Atom(symbol, float(index), 0.0, 0.0, atom_id=index)
        for index, symbol in enumerate(symbols)
    ]
    frame = readcon.ConFrame(
        cell=[20.0, 20.0, 20.0], angles=[90.0, 90.0, 90.0], atoms=atoms
    )
    readcon.write_con(str(path), [frame])


def _reactant(root: Path, cell: str) -> Path:
    suite, name = cell.split("/", 1)
    argv_path = (
        root
        / "results"
        / f"gpridge-0.5.0-{suite}-r1"
        / suite
        / name
        / "band"
        / "gprn.argv.json"
    )
    argv = json.loads(argv_path.read_text())
    raw = argv[argv.index("--reactant") + 1]
    return root / "data" / raw.split("/data/", 1)[1]


class CheckPackageElementsTest(unittest.TestCase):
    def test_every_package_element_resolves(self):
        cells = _cells()
        rows = _listed_elements()
        self.assertEqual([cell for cell, _ in rows], cells)
        self.assertEqual(len(rows), 44)
        with tempfile.TemporaryDirectory() as temporary:
            for cell, symbols in rows:
                self.assertTrue(symbols, cell)
                path = Path(temporary) / cell.replace("/", "_")
                path = path.with_suffix(".con")
                _write_con(path, symbols)
                _, numbers = check_package.read_con(str(path))
                self.assertEqual(
                    numbers.tolist(), [atomic_numbers[symbol] for symbol in symbols]
                )
                self.assertTrue(all(number > 0 for number in numbers), cell)
        symbols = {symbol for _, group in rows for symbol in group}
        self.assertEqual(
            atomic_numbers["Mg"],
            12,
        )
        self.assertEqual(atomic_numbers["Br"], 35)
        self.assertIn("Mg", symbols)
        self.assertIn("Br", symbols)

    def test_unknown_symbol_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "unknown.con"
            _write_con(path, ["Cu"])
            path.write_text(path.read_text().replace("\nCu\n", "\nXx\n"))
            with self.assertRaises(KeyError):
                check_package.read_con(str(path))

    def test_listed_elements_match_the_archived_geometries(self):
        root = Path(os.environ.get("GPRIDGE_ZENODO_EXTRACT", "/var/tmp/zenodo/extract"))
        if not (root / "data").is_dir():
            self.skipTest(f"no Zenodo extract at {root}")
        for cell, symbols in _listed_elements():
            path = _reactant(root, cell)
            _, numbers = check_package.read_con(str(path))
            actual = list(dict.fromkeys(chemical_symbols[number] for number in numbers))
            self.assertEqual(actual, symbols, cell)
            self.assertGreater(len(numbers), 0, cell)
            self.assertTrue(all(number > 0 for number in numbers), cell)
