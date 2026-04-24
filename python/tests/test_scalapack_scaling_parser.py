import csv
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PARSER = ROOT / "scripts" / "parse_scalapack_scaling_logs.py"


def run_parser(tmp_path, petmad_text):
    synth40 = tmp_path / "synth40.log"
    synth200 = tmp_path / "synth200.log"
    cuh2 = tmp_path / "cuh2.log"
    petmad = tmp_path / "petmad.log"
    output = tmp_path / "summary.csv"

    synth40.write_text("1 611.7 13.18\n2 402.0 8.27\n", encoding="utf-8")
    synth200.write_text("1 1800.0 45.0\n3 710.0 18.0\n", encoding="utf-8")
    cuh2.write_text("np=1\nWALL 45.66\nnp=2\nWALL 23.52\n", encoding="utf-8")
    petmad.write_text(petmad_text, encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            str(PARSER),
            "--synthetic-log",
            f"synthetic_n40={synth40}",
            "--synthetic-log",
            f"synthetic_n200={synth200}",
            "--cuh2-log",
            str(cuh2),
            "--petmad-log",
            str(petmad),
            "--petmad-ranks",
            "8,16",
            "--output",
            str(output),
        ],
        check=True,
        cwd=ROOT,
    )

    with output.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def select_rows(rows, benchmark):
    return [row for row in rows if row["benchmark"] == benchmark]


def test_parse_scalapack_scaling_logs_accepts_tagged_petmad(tmp_path):
    rows = run_parser(tmp_path, "np=8\nWALL 608\nnp=16\nWALL 420\n")
    petmad = select_rows(rows, "petmad")
    assert [(row["ranks"], row["value"]) for row in petmad] == [
        ("8", "608.0"),
        ("16", "420.0"),
    ]


def test_parse_scalapack_scaling_logs_falls_back_to_wall_order_for_petmad(tmp_path):
    rows = run_parser(tmp_path, "WALL 608\nWALL 420\n")
    petmad = select_rows(rows, "petmad")
    assert [(row["ranks"], row["value"]) for row in petmad] == [
        ("8", "608.0"),
        ("16", "420.0"),
    ]
