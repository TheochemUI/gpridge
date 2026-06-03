"""Aggregate per-trial JSON records into summary.csv + summary.md.

Invoked as a Snakemake `script:` -- expects snakemake.input (list of JSON
paths), snakemake.output.csv, snakemake.output.md, snakemake.params.baseline.
"""

import json
from pathlib import Path
from statistics import mean, stdev

import polars as pl

snakemake = snakemake  # type: ignore[name-defined]

records = []
for p in snakemake.input:
    try:
        records.append(json.loads(Path(p).read_text()))
    except Exception as exc:
        records.append({"system": "PARSE_ERROR", "path": str(p), "err": repr(exc)})

if not records:
    Path(snakemake.output.csv).write_text("system,config,ranks,trial\n")
    Path(snakemake.output.md).write_text("(no records)\n")
    raise SystemExit(0)

df = pl.DataFrame(records)
phase_wall_cols = (
    "accurate_wall_s",
    "gp_optimize_wall_s",
    "gp_fixed_theta_refresh_wall_s",
    "gp_predict_wall_s",
    "gp_mean_wall_s",
    "gp_variance_wall_s",
    "other_control_wall_s",
)
phase_call_cols = (
    "accurate_calls",
    "gp_optimize_calls",
    "gp_fixed_theta_refresh_calls",
    "gp_predict_calls",
    "gp_mean_calls",
    "gp_variance_calls",
)
optional_cols = phase_wall_cols + phase_call_cols + ("rc", "parity_reason")
for optional_col in optional_cols:
    if optional_col not in df.columns:
        df = df.with_columns(pl.lit(None).alias(optional_col))
df = df.with_columns(
    pl.col("wall_internal_s").cast(pl.Float64, strict=False),
    pl.col("evals").cast(pl.Int64, strict=False),
    pl.col("endpoint_eV").cast(pl.Float64, strict=False),
    pl.col("ranks").cast(pl.Int64, strict=False),
    pl.col("trial").cast(pl.Int64, strict=False),
    pl.col("rc").cast(pl.Int64, strict=False),
    *(pl.col(col).cast(pl.Float64, strict=False) for col in phase_wall_cols),
    *(pl.col(col).cast(pl.Int64, strict=False) for col in phase_call_cols),
)

df.write_csv(snakemake.output.csv)

# Per-(system, config, ranks) aggregates over accepted trials.
accepted = pl.col("rc").fill_null(0) == 0
screened = pl.col("rc").fill_null(0) == 125
agg = (
    df.group_by(["system", "config", "ranks"])
    .agg(
        pl.col("wall_internal_s").filter(accepted).mean().alias("wall_mean_s"),
        pl.col("wall_internal_s").filter(accepted).std().alias("wall_std_s"),
        pl.col("evals").filter(accepted).mean().alias("evals_mean"),
        pl.col("accurate_calls").filter(accepted).mean().alias("accurate_calls_mean"),
        pl.col("accurate_wall_s").filter(accepted).mean().alias("accurate_wall_mean_s"),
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
        pl.col("gp_mean_wall_s").filter(accepted).mean().alias("gp_mean_wall_mean_s"),
        pl.col("gp_variance_wall_s")
        .filter(accepted)
        .mean()
        .alias("gp_variance_wall_mean_s"),
        pl.col("other_control_wall_s")
        .filter(accepted)
        .mean()
        .alias("other_control_wall_mean_s"),
        pl.col("endpoint_eV").filter(accepted).mean().alias("endpoint_eV"),
        accepted.sum().alias("accepted_trials"),
        screened.sum().alias("screened_trials"),
        pl.col("parity_reason").drop_nulls().first().alias("parity_reason"),
        pl.len().alias("n_trials"),
    )
    .sort(["system", "ranks", "config"])
)

# Ratio vs baseline config at the same (system, ranks).
baseline = snakemake.params.baseline
baseline_df = (
    agg.filter(pl.col("config") == baseline)
    .select(["system", "ranks", pl.col("wall_mean_s").alias("baseline_wall_s")])
)
agg = agg.join(baseline_df, on=["system", "ranks"], how="left")
agg = agg.with_columns(
    (pl.col("wall_mean_s") / pl.col("baseline_wall_s")).alias("ratio_vs_baseline"),
)

# Render markdown table.
lines = ["# gpr_optim bench summary", "", f"Baseline config for ratios: `{baseline}`", ""]
for system in agg["system"].unique(maintain_order=True):
    sub = agg.filter(pl.col("system") == system)
    lines.append(f"## {system}")
    lines.append("")
    lines.append("| ranks | config | status | wall (s) | accurate (s) | gp opt (s) | gp pred (s) | trials | evals | accurate calls | endpoint (eV) | vs baseline |")
    lines.append("|-------|--------|--------|---------:|-------------:|-----------:|------------:|-------:|------:|---------------:|--------------:|------------:|")
    for r in sub.iter_rows(named=True):
        wmean = f"{r['wall_mean_s']:.3f}" if r["wall_mean_s"] is not None else "NA"
        wstd = (
            f" ± {r['wall_std_s']:.3f}"
            if r["wall_std_s"] is not None and r["accepted_trials"] > 1
            else ""
        )
        ev = f"{r['evals_mean']:.1f}" if r["evals_mean"] is not None else "NA"
        accurate = (
            f"{r['accurate_calls_mean']:.1f}"
            if r["accurate_calls_mean"] is not None
            else "NA"
        )
        accurate_wall = (
            f"{r['accurate_wall_mean_s']:.3f}"
            if r["accurate_wall_mean_s"] is not None
            else "NA"
        )
        gp_opt = (
            f"{r['gp_optimize_wall_mean_s']:.3f}"
            if r["gp_optimize_wall_mean_s"] is not None
            else "NA"
        )
        gp_pred = (
            f"{r['gp_predict_wall_mean_s']:.3f}"
            if r["gp_predict_wall_mean_s"] is not None
            else "NA"
        )
        ep = f"{r['endpoint_eV']:.5f}" if r["endpoint_eV"] is not None else "NA"
        ratio = (
            f"{r['ratio_vs_baseline']:.2f}x"
            if r["ratio_vs_baseline"] is not None
            else "NA"
        )
        status = f"{r['accepted_trials']}/{r['n_trials']} accepted"
        if r["screened_trials"]:
            status += f", {r['screened_trials']} screened"
            if r["parity_reason"]:
                status += f": {r['parity_reason']}"
        lines.append(
            f"| {r['ranks']} | `{r['config']}` | {status} | {wmean}{wstd} | "
            f"{accurate_wall} | {gp_opt} | {gp_pred} | {r['n_trials']} | "
            f"{ev} | {accurate} | {ep} | {ratio} |"
        )
    lines.append("")

Path(snakemake.output.md).write_text("\n".join(lines))
