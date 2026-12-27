#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""One fresh process per cell. Kinds alternate inside each repetition."""

import argparse
import subprocess
import sys
from pathlib import Path

from summarize_scale import (
    TOL,
    check_predictions,
    measurement,
    parse_pred,
    strong_summary,
)


def mixed_cells(sizes, threads):
    panel = [("panel", n, t) for n in sizes for t in threads]
    extras = [("base", n, 1) for n in sizes]
    mixed = []
    extra_at = 0
    for cell in panel:
        mixed.append(cell)
        if extra_at < len(extras):
            mixed.append(extras[extra_at])
            extra_at += 1
    mixed.extend(extras[extra_at:])
    return mixed


def status_line(stdout):
    for line in stdout.splitlines():
        if line.startswith("status "):
            return line
    return ""


def weak_cells(threads, rows_per_thread):
    cells = []
    for t in threads:
        n = rows_per_thread * t
        cells.append(("panel", n, t))
        cells.append(("base", n, 1))
    return cells


def machine_name():
    for argv in (["hostname", "-f"], ["uname", "-n"]):
        try:
            proc = subprocess.run(argv, text=True, capture_output=True)
        except FileNotFoundError:
            continue
        name = proc.stdout.strip()
        if proc.returncode == 0 and name:
            return name
    return "unknown"


def host_lines():
    lines = ["hostname " + machine_name()]
    lscpu = subprocess.run(["lscpu"], text=True, capture_output=True)
    if lscpu.returncode == 0:
        for raw in lscpu.stdout.splitlines():
            if any(
                key in raw
                for key in (
                    "Model name",
                    "Vendor ID",
                    "CPU family",
                    "Model:",
                    "Stepping",
                    "CPU(s):",
                    "Thread(s) per core",
                    "Core(s) per socket",
                    "Socket(s)",
                    "CPU max MHz",
                    "CPU min MHz",
                    "L3",
                )
            ):
                lines.append("lscpu " + " ".join(raw.split()))
    else:
        lines.append("lscpu missing")
    try:
        gpu = subprocess.run(["nvidia-smi", "-L"], text=True, capture_output=True)
    except FileNotFoundError:
        gpu = None
    if gpu is not None and gpu.returncode == 0 and gpu.stdout.strip():
        lines.append("gpu " + " ".join(gpu.stdout.split()))
    else:
        lines.append("gpu none")
        lines.append("gpu_note no device eigensolve is in this measurement")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="32,64,128,256")
    parser.add_argument("--threads", default="1,2,4,8")
    parser.add_argument("--reps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2183)
    parser.add_argument("--cell", default="build-omp/cell")
    parser.add_argument("--base-cell", default="build-omp/base_cell")
    parser.add_argument("--rows-per-thread", type=int, default=32)
    parser.add_argument("--summary", default="bench/omp/out/summary.txt")
    parser.add_argument("--stderr-log", default="bench/omp/out/scaling-err.log")
    args = parser.parse_args()
    sizes = [int(x) for x in args.sizes.split(",") if x]
    threads = [int(x) for x in args.threads.split(",") if x]
    if (
        not sizes
        or 1 not in threads
        or min(*sizes, *threads, args.reps, args.rows_per_thread) <= 0
        or len(set(sizes)) != len(sizes)
        or len(set(threads)) != len(threads)
    ):
        parser.error(
            "use positive sizes, workers (including 1) and repetitions without duplicates"
        )
    root = Path(__file__).resolve().parents[2]
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    tree = subprocess.check_output(
        ["git", "rev-parse", "HEAD^{tree}"], cwd=root, text=True
    ).strip()
    campaign = "python3 bench/omp/run_scale.py " + " ".join(sys.argv[1:])
    err_path = root / args.stderr_log
    err_path.parent.mkdir(parents=True, exist_ok=True)
    err = err_path.open("w")

    def emit(line, also_out=True):
        if also_out:
            print(line)
        print(line, file=err)

    emit(f"HEAD {head}")
    emit(f"TREE {tree}")
    emit(f"CMD {campaign}")
    host = host_lines()
    for line in host:
        emit(line)
    hostname = host[0].split(" ", 1)[1]
    ladders = [
        ("strong", mixed_cells(sizes, threads)),
        ("weak", weak_cells(threads, args.rows_per_thread)),
    ]
    failures = 0
    runs = 0
    preds = []
    ops = []
    for ladder, order in ladders:
        for rep in range(-1, args.reps):
            shift = (
                order[rep % len(order) :] + order[: rep % len(order)]
                if rep >= 0
                else order
            )
            for kind, n, t in shift:
                if kind == "base":
                    cell_cmd = [
                        str(root / args.base_cell),
                        "--n",
                        str(n),
                        "--seed",
                        str(args.seed),
                    ]
                else:
                    cell_cmd = [
                        str(root / args.cell),
                        "--n",
                        str(n),
                        "--threads",
                        str(t),
                        "--seed",
                        str(args.seed),
                    ]
                proc = subprocess.run(
                    cell_cmd, cwd=root, text=True, capture_output=True
                )
                line = status_line(proc.stdout)
                clock = measurement(line)
                bad = proc.returncode != 0 or clock is None
                if bad:
                    failures += 1
                if rep >= 0:
                    runs += 1
                    print(
                        f"rep {rep} ladder {ladder} kind {kind} "
                        f"exit {proc.returncode} {line if line else 'status missing'}"
                    )
                    parsed = parse_pred(line) if line else None
                    if parsed is None or parsed in ("dim", "nonfinite"):
                        failures += 1
                        print(
                            f"pred_reject kind {kind} n {n} threads {t} cause {parsed}"
                        )
                    else:
                        preds.append((kind, n, t, parsed))
                    if not bad and ladder == "strong":
                        ops.append((kind, n, t, clock))
                err.write(proc.stderr)
    mismatches = check_predictions(preds)
    failures += mismatches
    print(f"pred_mismatches {mismatches}")
    print(f"pred_tolerance {TOL}")
    print(f"failures {failures}")
    print(f"timed_rows {runs}")
    code = 1 if failures else 0
    write_summary(root / args.summary, head, tree, campaign, ops, code, hostname)
    emit(f"EXIT {code}")
    err.close()
    return code


def write_summary(path, head, tree, campaign, ops, code, hostname):
    lines = [
        f"HEAD {head}",
        f"TREE {tree}",
        f"CMD {campaign}",
        f"hostname {hostname}",
        "clock operation",
    ]
    if not code:
        lines.extend(strong_summary(ops))
    lines.append(f"EXIT {code}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
