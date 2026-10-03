#!/usr/bin/env python3
"""Report standalone dimer costs from retained native campaign records."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def nonnegative(value, name):
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def stage_cost(stage):
    calls = nonnegative(stage.get("calls"), "calls")
    if calls is not None and type(calls) is not int:
        raise ValueError("oracle calls must be integers")
    wall = nonnegative(stage.get("wall_s"), "wall_s")
    validation = nonnegative(stage.get("validation_wall_s", 0), "validation_wall_s")
    if wall is not None and validation is not None and validation > wall:
        raise ValueError("validation time exceeds its enclosing stage")
    return {
        "calls": calls,
        "calls_lower_bound": calls is None or not stage.get("calls_complete", False),
        "search_wall_s": (
            wall - validation if wall is not None and validation is not None else None
        ),
        "validation_wall_s": validation,
    }


def summarize_record(record, force=None):
    if record.get("case", {}).get("set") != "birkholz":
        raise ValueError("the dimer panel requires a Birkholz case")
    if record.get("method") not in (None, "gprd"):
        raise ValueError("the dimer panel requires the standalone GPRD method")
    band = record.get("band", {})
    dimer = record.get("dimer", {})
    preparation = record.get("seed_preparation", {})
    row = {
        "label": record["case"]["label"],
        "status": record.get("status", "missing"),
        "source_revision": record.get("runtime", {}).get("source_revision"),
        "dimer": stage_cost(dimer),
        "band_preparation": stage_cost(band) if band else None,
        "supplied_seed_preparation": preparation or None,
        "seed_result_sha256": record.get("band_reuse", {}).get("source_result_sha256"),
        "validation_calls": record.get("validation_calls"),
        "force_converged": None,
        "force_dimer_calls_upper_bound": None,
        "force_dimer_wall_upper_bound_s": None,
        "dimer_converged": bool(
            dimer.get("converged") and dimer.get("returncode") == 0
        ),
        "saddle_certified": None,
        "identity": record.get("identity"),
        "pipeline_search_calls": record.get("search_calls"),
        "pipeline_wall_s": record.get("pipeline_wall_s"),
        "error": record.get("error"),
    }
    if force is None:
        return row
    if force.get("label") != row["label"]:
        raise ValueError("force report label differs from the result")
    row["force_converged"] = force["force_converged"]
    row["saddle_certified"] = force["saddle_certified"]
    hit = force.get("first_force_hit")
    if hit is None:
        return row
    calls = hit.get("dimer_calls")
    if calls is None and hit.get("search_calls") is not None:
        # A terminal stencil reports the pipeline prefix. Its band cost can
        # be removed only when that complete prefix is known.
        if band and band.get("calls_complete") and band.get("calls") is not None:
            calls = hit["search_calls"] - band["calls"]
        elif not band:
            calls = hit["search_calls"]
    row["force_dimer_calls_upper_bound"] = nonnegative(calls, "force dimer calls")
    wall = force.get("force_hit_wall_upper_bound_s")
    if wall is not None:
        band_wall = band.get("wall_s") if band else 0
        if band_wall is not None:
            row["force_dimer_wall_upper_bound_s"] = nonnegative(
                wall - band_wall, "force dimer time"
            )
    return row


def summarize(campaign, force_report=None):
    campaign = Path(campaign)
    manifest = json.loads((campaign / "campaign.json").read_text())
    labels = set()
    for path in campaign.glob("launch-*.json"):
        launch = json.loads(path.read_text())
        if launch["set"] == "birkholz":
            labels.update(launch["labels"])
    if not labels:
        raise ValueError("a Birkholz launch record is required for the denominator")
    available = {
        case["label"] for case in manifest["cells"] if case["set"] == "birkholz"
    }
    if not labels <= available:
        raise ValueError("launch labels differ from the campaign manifest")
    force_cases = {}
    if force_report is not None:
        force_cases = {case["label"]: case for case in force_report["cases"]}
    rows = []
    for label in sorted(labels):
        path = campaign / "birkholz" / label / "result.json"
        record = {"case": {"set": "birkholz", "label": label}}
        force = force_cases.get(label)
        if path.is_file():
            raw = path.read_bytes()
            record = json.loads(raw)
            if force is not None:
                evidence = force.get("result") or {}
                if evidence.get("sha256") != hashlib.sha256(raw).hexdigest():
                    raise ValueError(
                        f"force report cites different result bytes: {label}"
                    )
        elif force is not None:
            raise ValueError(f"force report has no retained result: {label}")
        rows.append(summarize_record(record, force))
    return {
        "cost_scope": "standalone dimer; band preparation and validation separate",
        "force_cost_scope": "upper bounds at the first retained qualifying midpoint",
        "requested_cases": len(labels),
        "finished_cases": sum(row["status"] == "finished" for row in rows),
        "force_scored_cases": sum(row["force_converged"] is not None for row in rows),
        "force_converged_cases": sum(row["force_converged"] is True for row in rows),
        "dimer_converged_cases": sum(row["dimer_converged"] for row in rows),
        "saddle_certified_cases": sum(row["saddle_certified"] is True for row in rows),
        "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--force-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    force = json.loads(args.force_report.read_text()) if args.force_report else None
    report = summarize(args.campaign, force)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}))


if __name__ == "__main__":
    main()
