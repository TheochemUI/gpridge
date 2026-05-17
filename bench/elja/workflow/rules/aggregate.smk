# -*- mode: snakemake; -*-
"""Collapse all per-trial JSON records into CSV + markdown summary tables."""


def _all_jsons(wc):
    out = []
    rp = config["paths"]["results"]
    for system in config["systems"].keys():
        for cfg in config["configs"].keys():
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
