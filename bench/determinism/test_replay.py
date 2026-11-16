"""Regression checks for replay provenance and comparison coverage."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import compare
import run_uma_cells as replay


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cells = replay.read_cells(replay.HERE / "cells.txt")

    def write_csv(self, name, cells=None, **changes):
        path = self.root / name
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["cell", *compare.KEYS])
            writer.writeheader()
            for cell in self.cells if cells is None else cells:
                writer.writerow(
                    {
                        "cell": cell,
                        "calls": "3",
                        "irc": "matched",
                        "converged": "yes",
                        "exit_code": "0",
                        "band_con_sha256": "a" * 64,
                        "irc_record_sha256": "b" * 64,
                        **changes,
                    }
                )
        return path

    def run_compare(self, a, b, *extra):
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return compare.main([str(a), str(b), *extra])

    def test_full_repeated_results(self):
        self.assertEqual(self.run_compare(self.write_csv("a"), self.write_csv("b")), 0)

    def test_empty_csvs_are_not_evidence(self):
        self.assertEqual(
            self.run_compare(self.write_csv("a", []), self.write_csv("b", [])), 2
        )

    def test_duplicate_cells_are_rejected(self):
        a = self.write_csv("a", [*self.cells, self.cells[0]])
        self.assertEqual(self.run_compare(a, self.write_csv("b")), 2)

    def test_missing_cells_are_rejected_even_when_both_match(self):
        self.assertEqual(
            self.run_compare(
                self.write_csv("a", self.cells[:1]), self.write_csv("b", self.cells[:1])
            ),
            2,
        )

    def test_explicit_subset_is_supported(self):
        cells = self.root / "subset.txt"
        cells.write_text(self.cells[0] + "\n")
        self.assertEqual(
            self.run_compare(
                self.write_csv("a", self.cells[:1]),
                self.write_csv("b", self.cells[:1]),
                "--cells",
                str(cells),
            ),
            0,
        )

    def test_each_changed_observable_is_reported(self):
        a = self.write_csv("a")
        for key in compare.KEYS:
            with self.subTest(key=key):
                replacement = "7" if key in ("calls", "exit_code") else "changed"
                self.assertEqual(
                    self.run_compare(a, self.write_csv("b", **{key: replacement})), 1
                )

    def test_matching_failures_are_compared(self):
        values = {
            "calls": "",
            "irc": "",
            "converged": "no",
            "exit_code": "124",
            "band_con_sha256": "",
            "irc_record_sha256": "",
        }
        self.assertEqual(
            self.run_compare(
                self.write_csv("a", **values), self.write_csv("b", **values)
            ),
            0,
        )

    def test_missing_column_is_rejected(self):
        a = self.root / "a"
        a.write_text("cell,calls\nfoo/bar,2\n")
        self.assertEqual(self.run_compare(a, self.write_csv("b")), 2)

    def test_existing_outputs_are_preserved(self):
        for target in ("output", "csv"):
            with self.subTest(target=target):
                out = self.root / (target + "-out")
                csv_path = self.root / (target + "-csv")
                if target == "output":
                    out.mkdir()
                    marker = out / "keep.txt"
                else:
                    marker = csv_path
                marker.write_bytes(b"keep these bytes")
                argv = [
                    "replay",
                    "--gprn",
                    "gprn",
                    "--out",
                    str(out),
                    "--csv",
                    str(csv_path),
                ]
                with (
                    patch.object(sys, "argv", argv),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    with self.assertRaises(SystemExit) as error:
                        replay.main()
                self.assertEqual(error.exception.code, 2)
                self.assertEqual(marker.read_bytes(), b"keep these bytes")

    def test_cell_list_rejects_duplicates_empty_and_traversal(self):
        for text in ("", "foo/bar\nfoo/bar\n", "foo/..\n", "../bar\n"):
            with self.subTest(text=text):
                path = self.root / "cells"
                path.write_text(text)
                with self.assertRaises(ValueError):
                    replay.read_cells(path)

    def test_relative_paths_and_csv_labels_survive_cell_cwd(self):
        cell = self.cells[0]
        archive = replay.argv_path(self.root / "archive", cell)
        archive.parent.mkdir(parents=True)
        archive.write_text(
            json.dumps(
                ["gprn", "--reactant", "/old/data/input.con", "--write-con", "band.con"]
            )
        )

        def fake_run(cmd, cwd, **kwargs):
            self.assertTrue(Path(cwd).is_absolute())
            self.assertEqual(
                Path(cmd[cmd.index("--reactant") + 1]),
                self.root / "archive/data/input.con",
            )
            band = Path(cmd[cmd.index("--write-con") + 1])
            self.assertEqual(band, Path(cwd) / "band.con")
            band.write_bytes(b"measured band")
            kwargs["stdout"].write(
                "Oracle calls (to convergence): 3\nEndpoint connectivity: matched\nConverged: yes\n"
            )
            return type("Result", (), {"returncode": 0})()

        argv = [
            "replay",
            "--gprn",
            "gprn",
            "--out",
            "out",
            "--csv",
            "result.csv",
            "--label",
            "a,b",
            "--zenodo",
            "archive",
            "--core",
            "none",
            "--only",
            cell,
        ]
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            with (
                patch.object(sys, "argv", argv),
                patch.object(replay.subprocess, "run", fake_run),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(replay.main(), 0)
        finally:
            os.chdir(previous)
        with (self.root / "result.csv").open(newline="") as stream:
            (row,) = list(csv.DictReader(stream))
        self.assertEqual(row["label"], "a,b")
        self.assertEqual(
            row["band_con_sha256"], replay.sha256(self.root / "out" / cell / "band.con")
        )


if __name__ == "__main__":
    unittest.main()
