#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# ///
"""Serial local np=6 Baker/Hermes benchmark runner."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


BAKER_LABELS = [
    "01_hcn",
    "02_hcch",
    "03_h2co",
    "04_ch3o",
    "05_cyclopropyl",
    "06_bicyclobutane",
    "08_formyloxyethyl",
    "09_parentdielsalder",
    "10_tetrazine",
    "11_trans_butadiene",
    "12_ethane_h2_abstraction",
    "13_hf_abstraction",
    "14_vinyl_alcohol",
    "15_hocl",
    "16_h2po4_anion",
    "17_claisen",
    "18_silylene_insertion",
    "19_hnccs",
    "20_hconh3_cation",
    "21_acrolein_rot",
    "22_hconhoh",
    "23_hcn_h2",
    "24_h2cnh",
    "25_hcnh2",
]


def run(cmd: list[str]) -> int:
    print(" ".join(cmd), flush=True)
    return subprocess.run(cmd, check=False).returncode


def append_summary(json_path: Path, summary_path: Path) -> None:
    try:
        row = json.loads(json_path.read_text())
    except FileNotFoundError:
        row = {"json": str(json_path), "rc": "missing-json"}
    with summary_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def baker_commands(args: argparse.Namespace) -> list[tuple[str, list[str], Path]]:
    out: list[tuple[str, list[str], Path]] = []
    for label in BAKER_LABELS:
        base = args.baker_root / label / "initial"
        reactant = base / "ipath_000.con"
        product = base / "ipath_001.con"
        for mode, use_mmf in (("gp_oie", "false"), ("gp_oci_oie", "true")):
            system = f"baker_{mode}_{label}_np6_local"
            log = args.out_dir / f"{system}.log"
            json_path = args.out_dir / f"{system}.json"
            sys_args = (
                f"--reactant {reactant} --product {product} "
                f"--potential metatomic --model {args.model} --nebmode gp_oie "
                "--nimages 18 --converged-force 0.0514221 "
                "--max-iterations 1000 --idpp true --sidpp true "
                "--sidpp-geodesic true --geometric-spring false "
                f"--use-mmf {use_mmf}"
            )
            cmd = [
                "timeout",
                str(args.timeout_s),
                str(args.repo / "bench/elja/workflow/scripts/run_one.sh"),
                "--repo",
                str(args.repo),
                "--build-dir",
                args.build_dir,
                "--pixi-env",
                args.pixi_env,
                "--bin-name",
                "gprn",
                "--ranks",
                str(args.ranks),
                "--system",
                system,
                "--cfg",
                "map_scg_hssvd_nonorm",
                "--trial",
                "1",
                "--log",
                str(log),
                "--json",
                str(json_path),
                "--sys-args",
                sys_args,
                "--cfg-flags",
                "--uncertainty-mode map --hyperparameter-mode scg --gp-hssvd true --gp-no-output-norm true",
                "--max-internal-wall-s",
                str(args.max_internal_wall_s),
                "--require-nonnegative-barriers",
            ]
            out.append((system, cmd, json_path))
    return out


def hermes_commands(args: argparse.Namespace) -> list[tuple[str, list[str], Path]]:
    out: list[tuple[str, list[str], Path]] = []
    for spin_dir in ("singlet", "doublet"):
        root = args.hermes_fixtures / spin_dir
        if not root.exists():
            continue
        for case_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            system = f"hermes_{spin_dir}_{case_dir.name}_np6_local"
            log = args.out_dir / f"{system}.log"
            json_path = args.out_dir / f"{system}.json"
            sys_args = (
                f"--pos {case_dir / 'pos.con'} "
                f"--orient {case_dir / 'direction.dat'} "
                f"--config {case_dir / 'params.bin'} "
                f"--potential metatomic --model {args.model} "
                "--profile-dimer-times true"
            )
            cmd = [
                "timeout",
                str(args.timeout_s),
                str(args.repo / "bench/elja/workflow/scripts/run_one.sh"),
                "--repo",
                str(args.repo),
                "--build-dir",
                args.build_dir,
                "--pixi-env",
                args.pixi_env,
                "--bin-name",
                "gprd",
                "--ranks",
                str(args.ranks),
                "--system",
                system,
                "--cfg",
                "map_scg_hssvd_nonorm",
                "--trial",
                "1",
                "--log",
                str(log),
                "--json",
                str(json_path),
                "--sys-args",
                sys_args,
                "--cfg-flags",
                "--uncertainty-mode map --hyperparameter-mode scg --gp-hssvd true --gp-no-output-norm true",
                "--max-internal-wall-s",
                str(args.max_internal_wall_s),
            ]
            out.append((system, cmd, json_path))
    return out


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", choices=["baker", "hermes"])
    parser.add_argument("--repo", type=Path, default=repo)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/gpr_optim_np6_campaign"))
    parser.add_argument("--build-dir", default="build-local-readcon-release")
    parser.add_argument("--pixi-env", default="scalapack")
    parser.add_argument("--ranks", type=int, default=6)
    parser.add_argument("--timeout-s", type=int, default=90)
    parser.add_argument("--max-internal-wall-s", type=float, default=30.0)
    parser.add_argument(
        "--model",
        type=Path,
        default=repo / "bench_data/petmad/pet-mad-s-v1.5.0.pt",
    )
    parser.add_argument(
        "--baker-root",
        type=Path,
        default=Path("/home/rgoswami/Git/Github/epfl/pixi_envs/repro/nebmmf_repro/eonRuns/resources/icFSM/baker"),
    )
    parser.add_argument(
        "--hermes-fixtures",
        type=Path,
        default=repo.parent / "hermes_dimer_fixtures",
    )
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    commands = baker_commands(args) if args.campaign == "baker" else hermes_commands(args)
    if args.list:
        for system, _, _ in commands:
            print(system)
        return 0
    if not commands:
        print(f"no {args.campaign} cases found", file=sys.stderr)
        return 2

    summary = args.out_dir / f"{args.campaign}_summary.jsonl"
    summary.write_text("", encoding="utf-8")
    status = 0
    for system, cmd, json_path in commands:
        print(f"==> {system}", flush=True)
        rc = run(cmd)
        append_summary(json_path, summary)
        if rc != 0:
            status = rc
    print(summary)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
