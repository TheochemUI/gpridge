# -*- mode: snakemake; -*-
"""Collapse all per-trial JSON records into CSV + markdown summary tables."""


def _all_jsons(wc):
    # Honour the same restrict_systems / restrict_configs scoping the
    # `all` rule's expansion uses, so a focused example config that
    # only fans out 24 cells produces a 24-row summary, not a 125-row
    # one full of NULLs.
    out = []
    rp = config["paths"]["results"]
    keep_systems = set(config.get("restrict_systems") or
                       config["systems"].keys())
    keep_configs = set(config.get("restrict_configs") or
                       config["configs"].keys())
    for system in config["systems"].keys():
        if system not in keep_systems:
            continue
        for cfg in config["configs"].keys():
            if cfg not in keep_configs:
                continue
            for ranks in config["ranks"]:
                for trial in range(1, int(config["trials"]) + 1):
                    out.append(
                        f"{rp}/{system}/{cfg}/np{ranks}/trial{trial}/run.json"
                    )
    return out


rule aggregate_summary:
    """Aggregate per-trial JSONs into a CSV and a markdown table."""
    input:
        _all_jsons,
    output:
        csv=config["paths"]["results"] + "/summary.csv",
        md=config["paths"]["results"] + "/summary.md",
    params:
        baseline="map_scg",
    script:
        "../scripts/aggregate.py"
