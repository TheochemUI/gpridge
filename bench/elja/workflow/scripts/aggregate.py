#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["polars>=1"]
# ///
"""Aggregate per-trial JSON records into summary.csv + summary.md.

The script runs either as a Snakemake ``script:`` target with an injected
``snakemake`` object, or directly via ``uv run --script`` for focused CSV
regression tests.
"""

import argparse
import json
from pathlib import Path
from typing import Iterable

import polars as pl


PARSE_ERROR_RC = 126
REQUIRED_COLS = (
    "system",
    "config",
    "ranks",
    "trial",
    "wall_internal_s",
    "evals",
    "endpoint_eV",
)
PHASE_WALL_COLS = (
    "accurate_wall_s",
    "gp_optimize_wall_s",
    "gp_fixed_theta_refresh_wall_s",
    "gp_predict_wall_s",
    "gp_mean_wall_s",
    "gp_variance_wall_s",
    "gp_mode_wall_s",
    "other_control_wall_s",
)
PHASE_CALL_COLS = (
    "accurate_calls",
    "gp_optimize_calls",
    "gp_fixed_theta_refresh_calls",
    "gp_predict_calls",
    "gp_mean_calls",
    "gp_variance_calls",
    "gp_mode_calls",
)


def load_records(paths: Iterable[Path | str]) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for path_like in paths:
        path = Path(path_like)
        try:
            record = json.loads(path.read_text())
            if not isinstance(record, dict):
                raise ValueError("trial JSON must be an object")
            records.append(record)
        except Exception as exc:
            records.append(
                {
                    "system": "PARSE_ERROR",
                    "config": "PARSE_ERROR",
                    "ranks": 0,
                    "trial": 0,
                    "rc": PARSE_ERROR_RC,
                    "path": str(path),
                    "failure_reason": f"json parse error: {exc!r}",
                }
            )
    return records


def ensure_columns(df: pl.DataFrame) -> pl.DataFrame:
    optional_cols = (
        REQUIRED_COLS
        + PHASE_WALL_COLS
        + PHASE_CALL_COLS
        + ("rc", "parity_reason", "failure_reason")
    )
    for optional_col in optional_cols:
        if optional_col not in df.columns:
            df = df.with_columns(pl.lit(None).alias(optional_col))
    return df.with_columns(
        pl.col("wall_internal_s").cast(pl.Float64, strict=False),
        pl.col("evals").cast(pl.Int64, strict=False),
        pl.col("endpoint_eV").cast(pl.Float64, strict=False),
        pl.col("ranks").cast(pl.Int64, strict=False),
        pl.col("trial").cast(pl.Int64, strict=False),
        pl.col("rc").cast(pl.Int64, strict=False),
        *(pl.col(col).cast(pl.Float64, strict=False) for col in PHASE_WALL_COLS),
        *(pl.col(col).cast(pl.Int64, strict=False) for col in PHASE_CALL_COLS),
    )


def aggregate_trials(df: pl.DataFrame, baseline: str) -> pl.DataFrame:
    accepted = (pl.col("rc") == 0).fill_null(False)
    screened = (pl.col("rc") == 125).fill_null(False)
    failed = (~accepted) & (~screened)
    agg = (
        df.group_by(["system", "config", "ranks"])
        .agg(
            pl.col("wall_internal_s").filter(accepted).mean().alias("wall_mean_s"),
            pl.col("wall_internal_s").filter(accepted).std().alias("wall_std_s"),
            pl.col("evals").filter(accepted).mean().alias("evals_mean"),
            pl.col("accurate_calls")
            .filter(accepted)
            .mean()
            .alias("accurate_calls_mean"),
            pl.col("accurate_wall_s")
            .filter(accepted)
            .mean()
            .alias("accurate_wall_mean_s"),
            pl.col("gp_optimize_wall_s")
            .filter(accepted)
            .mean()
            .alias("gp_optimize_wall_mean_s"),
            pl.col("gp_fixed_theta_refresh_wall_s")
            .filter(accepted)
            .mean()
            .alias("gp_fixed_theta_refresh_wall_mean_s"),
            pl.col("gp_predict_wall_s")
            .filter(accepted)
            .mean()
            .alias("gp_predict_wall_mean_s"),
            pl.col("gp_mean_wall_s")
            .filter(accepted)
            .mean()
            .alias("gp_mean_wall_mean_s"),
            pl.col("gp_variance_wall_s")
            .filter(accepted)
            .mean()
            .alias("gp_variance_wall_mean_s"),
            pl.col("gp_mode_wall_s")
            .filter(accepted)
            .mean()
            .alias("gp_mode_wall_mean_s"),
            pl.col("other_control_wall_s")
            .filter(accepted)
            .mean()
            .alias("other_control_wall_mean_s"),
            pl.col("endpoint_eV").filter(accepted).mean().alias("endpoint_eV"),
            accepted.sum().alias("accepted_trials"),
            screened.sum().alias("screened_trials"),
            failed.sum().alias("failed_trials"),
            pl.col("parity_reason").drop_nulls().first().alias("parity_reason"),
            pl.col("failure_reason").drop_nulls().first().alias("failure_reason"),
            pl.col("gp_mode_calls").filter(accepted).mean().alias("gp_mode_calls_mean"),
            pl.len().alias("n_trials"),
        )
        .sort(["system", "ranks", "config"])
    )

    baseline_df = agg.filter(pl.col("config") == baseline).select(
        ["system", "ranks", pl.col("wall_mean_s").alias("baseline_wall_s")]
    )
    agg = agg.join(baseline_df, on=["system", "ranks"], how="left")
    return agg.with_columns(
        (pl.col("wall_mean_s") / pl.col("baseline_wall_s")).alias("ratio_vs_baseline"),
    )


def fmt_optional(value: object, fmt: str) -> str:
    return fmt.format(value) if value is not None else "NA"


def render_markdown(agg: pl.DataFrame, baseline: str) -> str:
    lines = [
        "# gpr_optim bench summary",
        "",
        f"Baseline config for ratios: `{baseline}`",
        "",
    ]
    for system in agg["system"].unique(maintain_order=True):
        sub = agg.filter(pl.col("system") == system)
        lines.append(f"## {system}")
        lines.append("")
        lines.append(
            "| ranks | config | status | wall (s) | accurate (s) | gp opt (s) | "
            "gp pred (s) | gp mode (s) | trials | evals | accurate calls | endpoint (eV) | "
            "vs baseline |"
        )
        lines.append(
            "|-------|--------|--------|---------:|-------------:|-----------:|"
            "------------:|------------:|-------:|------:|---------------:|--------------:|"
            "------------:|"
        )
        for row in sub.iter_rows(named=True):
            wall = fmt_optional(row["wall_mean_s"], "{:.3f}")
            if row["wall_std_s"] is not None and row["accepted_trials"] > 1:
                wall += f" +/- {row['wall_std_s']:.3f}"
            status = f"{row['accepted_trials']}/{row['n_trials']} accepted"
            if row["screened_trials"]:
                status += f", {row['screened_trials']} screened"
                if row["parity_reason"]:
                    status += f": {row['parity_reason']}"
            if row["failed_trials"]:
                status += f", {row['failed_trials']} failed"
                if row["failure_reason"]:
                    status += f": {row['failure_reason']}"

            ratio = fmt_optional(row["ratio_vs_baseline"], "{:.2f}x")
            lines.append(
                f"| {row['ranks']} | `{row['config']}` | {status} | {wall} | "
                f"{fmt_optional(row['accurate_wall_mean_s'], '{:.3f}')} | "
                f"{fmt_optional(row['gp_optimize_wall_mean_s'], '{:.3f}')} | "
                f"{fmt_optional(row['gp_predict_wall_mean_s'], '{:.3f}')} | "
                f"{fmt_optional(row['gp_mode_wall_mean_s'], '{:.3f}')} | "
                f"{row['n_trials']} | "
                f"{fmt_optional(row['evals_mean'], '{:.1f}')} | "
                f"{fmt_optional(row['accurate_calls_mean'], '{:.1f}')} | "
                f"{fmt_optional(row['endpoint_eV'], '{:.5f}')} | {ratio} |"
            )
        lines.append("")
    return "\n".join(lines)


def aggregate_json_records(
    input_paths: Iterable[Path | str],
    csv_path: Path,
    md_path: Path,
    baseline: str,
) -> None:
    records = load_records(input_paths)
    if not records:
        csv_path.write_text("system,config,ranks,trial\n")
        md_path.write_text("(no records)\n")
        return

    df = ensure_columns(pl.DataFrame(records))
    df.write_csv(csv_path)
    md_path.write_text(render_markdown(aggregate_trials(df, baseline), baseline))


def main() -> None:
    if "snakemake" in globals():
        smk = globals()["snakemake"]
        aggregate_json_records(
            smk.input,
            Path(smk.output.csv),
            Path(smk.output.md),
            str(smk.params.baseline),
        )
        return

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="*", type=Path, default=[])
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--md", type=Path, required=True)
    parser.add_argument("--baseline", default="map_scg")
    args = parser.parse_args()

    aggregate_json_records(args.input, args.csv, args.md, args.baseline)


if __name__ == "__main__" or "snakemake" in globals():
    main()
