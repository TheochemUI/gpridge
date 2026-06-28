#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["click>=8.1"]
# ///
"""Serial local Baker/Hermes benchmark runner."""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import click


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

BAKER_VARIANTS = {
    "gp_oie": "false",
    "gp_oci_oie": "true",
}


def split_csv(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def run(cmd: list[str]) -> int:
    print(shlex.join(cmd), flush=True)
    return subprocess.run(cmd, check=False).returncode


def load_row(json_path: Path) -> dict:
    try:
        return json.loads(json_path.read_text())
    except FileNotFoundError:
        return {"json": str(json_path), "rc": "missing-json"}


def write_summary(json_paths: list[Path], summary_path: Path,
                  workers: int | None) -> None:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(load_row, json_paths))
    with summary_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            row.setdefault("json", "")
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def append_summary_row(json_path: Path, summary_path: Path) -> None:
    with summary_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(load_row(json_path), sort_keys=True) + "\n")


def baker_commands(args: SimpleNamespace) -> list[tuple[str, list[str], Path]]:
    out: list[tuple[str, list[str], Path]] = []
    selected_labels = split_csv(args.labels)
    selected_variants = split_csv(args.variants)
    for label in BAKER_LABELS:
        if selected_labels is not None and label not in selected_labels:
            continue
        base = args.baker_root / label / "initial"
        reactant = base / "ipath_000.con"
        product = base / "ipath_001.con"
        for mode, use_mmf in BAKER_VARIANTS.items():
            if selected_variants is not None and mode not in selected_variants:
                continue
            system = f"baker_{mode}_{label}_np{args.ranks}_local"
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
                f"--uncertainty-mode {args.uncertainty_mode} --hyperparameter-mode scg --gp-hssvd true --gp-no-output-norm true",
                "--max-internal-wall-s",
                str(args.max_internal_wall_s),
                "--require-nonnegative-barriers",
            ]
            out.append((system, cmd, json_path))
    return out


def hermes_commands(args: SimpleNamespace) -> list[tuple[str, list[str], Path]]:
    out: list[tuple[str, list[str], Path]] = []
    selected_labels = split_csv(args.labels)
    for spin_dir in ("singlet", "doublet"):
        root = args.hermes_fixtures / spin_dir
        if not root.exists():
            continue
        for case_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            label = f"{spin_dir}/{case_dir.name}"
            if selected_labels is not None and label not in selected_labels:
                continue
            system = f"hermes_{spin_dir}_{case_dir.name}_np{args.ranks}_local"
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
                f"--uncertainty-mode {args.uncertainty_mode} --hyperparameter-mode scg --gp-hssvd true --gp-no-output-norm true",
                "--max-internal-wall-s",
                str(args.max_internal_wall_s),
            ]
            out.append((system, cmd, json_path))
    return out


REPO = Path(__file__).resolve().parents[1]


def hex_time_stamp() -> str:
    return f"{time.time_ns():x}"


def default_campaign_out_dir(campaign: str, stamp: str | None = None) -> Path:
    return Path("/tmp") / f"gpr_optim_{campaign}_{stamp or hex_time_stamp()}"


def resolve_campaign_out_dir(campaign: str, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    return default_campaign_out_dir(campaign)


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("campaign", type=click.Choice(["baker", "hermes"]))
@click.option("--repo", type=click.Path(path_type=Path), default=REPO,
              show_default=True)
@click.option("--out-dir", type=click.Path(path_type=Path),
              default=None, show_default="hex timestamp under /tmp")
@click.option("--build-dir", default="build-local-readcon-release",
              show_default=True)
@click.option("--pixi-env", default="scalapack", show_default=True)
@click.option("--ranks", type=int, default=6, show_default=True)
@click.option("--timeout-s", type=int, default=90, show_default=True)
@click.option("--max-internal-wall-s", type=float, default=30.0,
              show_default=True)
@click.option("--model", type=click.Path(path_type=Path),
              default=REPO / "bench_data/petmad/pet-mad-s-v1.5.0.pt",
              show_default=True)
@click.option("--baker-root", type=click.Path(path_type=Path),
              default=Path("/home/rgoswami/Git/Github/TheochemUI/pixi_envs/repro/nebmmf_repro/eonRuns/resources/icFSM/baker"),
              show_default=True)
@click.option("--hermes-fixtures", type=click.Path(path_type=Path),
              default=REPO.parent / "hermes_dimer_fixtures",
              show_default=True)
@click.option("--harvest-workers", type=int, default=None,
              help="Process count for JSON summary harvesting.")
@click.option("--uncertainty-mode", "uncertainty_mode", default="map", show_default=True)
@click.option("--labels", default=None,
              help="Comma-separated Baker labels or Hermes spin/case labels.")
@click.option("--variants", default=None,
              help="Comma-separated Baker variants: gp_oie,gp_oci_oie.")
@click.option("--list-cases", "list_cases", is_flag=True,
              help="Print cases without running them.")
def main(**kwargs: object) -> None:
    args = SimpleNamespace(**kwargs)
    args.out_dir = resolve_campaign_out_dir(args.campaign, args.out_dir)
    if args.variants and args.campaign != "baker":
        raise click.ClickException("--variants applies only to baker")
    selected_variants = split_csv(args.variants)
    unknown_variants = (selected_variants or set()) - set(BAKER_VARIANTS)
    if unknown_variants:
        raise click.ClickException(
            "unknown Baker variants: " + ",".join(sorted(unknown_variants)))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    commands = baker_commands(args) if args.campaign == "baker" else hermes_commands(args)
    if args.list_cases:
        for system, _, _ in commands:
            click.echo(system)
        return
    if not commands:
        raise click.ClickException(f"no {args.campaign} cases found")

    summary = args.out_dir / f"{args.campaign}_summary.jsonl"
    summary.write_text("", encoding="utf-8")
    status = 0
    json_paths: list[Path] = []
    for system, cmd, json_path in commands:
        click.echo(f"==> {system}")
        rc = run(cmd)
        json_paths.append(json_path)
        append_summary_row(json_path, summary)
        if rc != 0:
            status = rc
    write_summary(json_paths, summary, args.harvest_workers)
    click.echo(str(summary))
    if status != 0:
        raise SystemExit(status)


if __name__ == "__main__":
    main()
