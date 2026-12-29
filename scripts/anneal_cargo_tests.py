#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Build the anneal test harnesses, then run a fast or slow selection.

The fast selection is the timed meson test. It executes harnesses that the
build already produced. The slow selection is the packaging contract, the
compile-fail probes, the replica ladder, the longer searches, and the
crate's rust doctests.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Keep the expensive integration harnesses in the fully checked slow suite.
# Each binary belongs to exactly one selection.
SLOW_BINS = (
    "adaptive_record_hold",  # full adaptive LJ75 hold search
    "ledger_parity",  # replay and compare the evaluation ledgers
    "package_contract",  # 681.60s, nested cargo package
    "compile_contracts",  # 35.62s, rustc compile-fail probes
    "replica_ladder",  # 9.99s
    "cloud_hop_compare",  # 3.32s
    "lj_causal_runner",  # 3.10s
    "hop_stop",  # 2.04s
    "knockouts",  # 1.50s
    "cloud_hop_search",  # 1.37s
    "cap_twist_leave",  # 1.36s
    "plateau_heat",  # 1.32s
    "two_phase_search",  # 23.49s locally, 32 LJ38 searches
    "water_stop_target",  # 8.67s locally, 200_000-step water walks
    "paper_controls",  # 12.86s locally, example harness
    "target_tol_lint",  # 7s locally, source lint
    "adaptive_record_hold",  # 31.51s on ubuntu-latest, LJ38/LJ75 searches
    "ledger_parity",  # 10.37s on ubuntu-latest, 36 LJ cluster searches
    "no_motif_constants",  # 1.10s on ubuntu-latest, source-tree lint
)
LIB_NAME = "anneal_core"
# These two extend the lib harness well past the other unit tests.
SLOW_LIB_TESTS = (
    "dos::tests::flat_sampling_crosses_the_funnel_barrier_and_metropolis_does_not",
    "methods::floor_exit::tests::cover_climb_and_plain_quench_from_the_lj75_icosahedron",
)


def _cargo_base(cargo: str, manifest: str, target_dir: str) -> list[str]:
    return [
        cargo,
        "test",
        "--locked",
        "--manifest-path",
        manifest,
        "--target-dir",
        target_dir,
    ]


def _cargo_json(cmd: list[str]) -> tuple[int, list[dict[str, object]], bool]:
    """Run cargo and return (code, compiler artifacts, failed)."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        text=True,
    )
    artifacts: list[dict[str, object]] = []
    failed = False
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.strip()
        if not line.startswith("{"):
            if line:
                print(line, flush=True)
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            print(line, flush=True)
            continue
        reason = msg.get("reason")
        if reason == "compiler-artifact":
            if not msg.get("fresh", False):
                target = msg.get("target") or {}
                print(f"Compiling {target.get('name', '?')}", flush=True)
            artifacts.append(msg)
        elif reason == "compiler-message":
            rendered = (msg.get("message") or {}).get("rendered")
            if rendered:
                sys.stdout.write(rendered)
                if not rendered.endswith("\n"):
                    sys.stdout.write("\n")
        elif reason == "build-finished" and not msg.get("success", False):
            failed = True
    code = proc.wait()
    if code != 0:
        failed = True
    return code, artifacts, failed


def build(cargo: str, manifest: str, target_dir: str, list_path: Path) -> int:
    started = time.perf_counter()
    cmd = _cargo_base(cargo, manifest, target_dir) + [
        "--no-run",
        "--message-format=json",
    ]
    code, artifacts, failed = _cargo_json(cmd)
    harnesses: list[dict[str, object]] = []
    seen: set[str] = set()
    for msg in artifacts:
        if not (msg.get("profile") or {}).get("test"):
            continue
        executable = msg.get("executable")
        if not isinstance(executable, str) or executable == "":
            continue
        if executable in seen:
            continue
        seen.add(executable)
        target = msg.get("target") or {}
        kinds = target.get("kind") or []
        harnesses.append(
            {
                "name": target.get("name"),
                "kinds": list(kinds),
                "executable": executable,
            }
        )
    if failed:
        print(
            f"anneal harness build failed in {time.perf_counter() - started:.1f}s",
            file=sys.stderr,
        )
        return code or 1
    # `cargo test --doc --no-run` is rejected by cargo. Doctests compile
    # when the slow suite runs them.
    if not harnesses:
        print("anneal harness build produced no test executables", file=sys.stderr)
        return 1
    names = {rec["name"] for rec in harnesses}
    missing = [name for name in (*SLOW_BINS, LIB_NAME) if name not in names]
    if missing:
        print(
            "anneal harness build missed " + ", ".join(missing),
            file=sys.stderr,
        )
        return 1
    lib = next(harness for harness in harnesses if _is_lib(harness))
    listing = subprocess.run(
        [str(lib["executable"]), "--list", "--format", "terse"],
        cwd=Path(manifest).resolve().parent,
        capture_output=True,
        text=True,
        check=True,
    )
    lib_tests = {line.removesuffix(": test") for line in listing.stdout.splitlines()}
    missing = set(SLOW_LIB_TESTS) - lib_tests
    if missing:
        print(
            "anneal lib harness missed " + ", ".join(sorted(missing)), file=sys.stderr
        )
        return 1
    list_path.parent.mkdir(parents=True, exist_ok=True)
    list_path.write_text(json.dumps(harnesses, indent=2) + "\n", encoding="utf-8")
    elapsed = time.perf_counter() - started
    print(
        f"anneal harness build wrote {len(harnesses)} executables in {elapsed:.1f}s",
        flush=True,
    )
    return 0


def _load(list_path: Path) -> list[dict[str, object]]:
    data = json.loads(list_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise RuntimeError(f"{list_path} has no harnesses")
    return data


def _is_lib(rec: dict[str, object]) -> bool:
    kinds = rec.get("kinds") or []
    return rec.get("name") == LIB_NAME and "lib" in kinds


def _run_exe(
    executable: str, args: list[str], env: dict[str, str], workdir: Path
) -> int:
    path = Path(executable)
    if not path.is_file():
        print(f"missing harness {executable}", file=sys.stderr)
        return 1
    label = path.name
    if args:
        label = f"{label} {' '.join(args)}"
    print(f"anneal-run {label}", flush=True)
    started = time.perf_counter()
    proc = subprocess.run([executable, *args], cwd=workdir, env=env, check=False)
    elapsed = time.perf_counter() - started
    print(
        f"anneal-bin {path.name} exit={proc.returncode} seconds={elapsed:.2f}",
        flush=True,
    )
    return proc.returncode


def run_selected(
    list_path: Path,
    select: str,
    cargo: str,
    manifest: str,
    target_dir: str,
) -> int:
    records = _load(list_path)
    env = dict(os.environ)
    workdir = Path(manifest).resolve().parent
    if cargo:
        env["CARGO"] = cargo
    started = time.perf_counter()
    failed = 0
    ran = 0
    lib = next((rec for rec in records if _is_lib(rec)), None)
    if select == "fast":
        if lib is None:
            print("anneal lib harness is absent from the build list", file=sys.stderr)
            return 1
        skips: list[str] = []
        for name in SLOW_LIB_TESTS:
            skips.extend(["--skip", name])
        code = _run_exe(str(lib["executable"]), skips, env, workdir)
        ran += 1
        failed += code != 0
        for rec in records:
            if rec is lib or rec.get("name") in SLOW_BINS:
                continue
            code = _run_exe(str(rec["executable"]), [], env, workdir)
            ran += 1
            failed += code != 0
    elif select == "slow":
        for rec in records:
            if rec.get("name") not in SLOW_BINS:
                continue
            code = _run_exe(str(rec["executable"]), [], env, workdir)
            ran += 1
            failed += code != 0
        if lib is None:
            print("anneal lib harness is absent from the build list", file=sys.stderr)
            return 1
        for name in SLOW_LIB_TESTS:
            code = _run_exe(str(lib["executable"]), [name, "--exact"], env, workdir)
            ran += 1
            failed += code != 0
        doc_cmd = _cargo_base(cargo, manifest, target_dir) + ["--doc"]
        print("anneal-run doctests", flush=True)
        doc_started = time.perf_counter()
        doc = subprocess.run(doc_cmd, env=env, check=False)
        print(
            f"anneal-bin doctests exit={doc.returncode} "
            f"seconds={time.perf_counter() - doc_started:.2f}",
            flush=True,
        )
        ran += 1
        failed += doc.returncode != 0
    else:
        print(f"unknown selection {select}", file=sys.stderr)
        return 2
    elapsed = time.perf_counter() - started
    print(
        f"anneal-cargo-summary select={select} seconds={elapsed:.2f} "
        f"binaries={ran} failed={failed}",
        flush=True,
    )
    if ran == 0:
        print("anneal selection ran no harness", file=sys.stderr)
        return 1
    return 1 if failed else 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("build", "run"))
    parser.add_argument("--cargo", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--target-dir", required=True)
    parser.add_argument("--list", required=True, dest="list_path")
    parser.add_argument("--select", choices=("fast", "slow"))
    args = parser.parse_args(argv)
    if args.mode == "build":
        return build(args.cargo, args.manifest, args.target_dir, Path(args.list_path))
    if not args.select:
        print("run requires --select", file=sys.stderr)
        return 2
    return run_selected(
        Path(args.list_path),
        args.select,
        args.cargo,
        args.manifest,
        args.target_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
