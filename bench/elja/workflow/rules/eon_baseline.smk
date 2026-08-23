# -*- mode: snakemake; -*-
"""eOn UMA baseline arms (ocineb + improved dimer) on the same AOTI
packages, sidecars, and endpoint set as the gprn campaign arms.

Config spec (absent => no targets):

eon_baselines:
  endpoints_dir: bench_data/baker/endpoints-irc     # relative to repo
  labels: [01_hcn, ...]
  model_template: bench_data/uma/uma-s-1p1-omol-<label>.elja.pt2
  eonclient: /abs/path/to/eonclient
  engine_path: /abs/path/to/libuma_engine.so
  eon_lib_dirs: /abs/eon/prefix/lib                 # optional extra dirs
  results: results_eon_uma
  images: 18
  converged_force: 0.0514221
  max_iterations: 1000
"""

import os


def _eon_spec():
    return config.get("eon_baselines") or {}


def _eon_results():
    return _eon_spec().get("results", "results_eon_uma")


def _eon_repo(wc=None):
    return os.path.abspath(config["paths"]["repo"])


def _eon_python(wc=None):
    # The repo-level scalapack env carries ase for the mint step.
    return os.path.join(_eon_repo(), ".pixi/envs",
                        config["paths"]["pixi_env"], "bin/python")


def eon_baseline_targets():
    spec = _eon_spec()
    if not spec:
        return []
    rp = _eon_results()
    return [
        f"{rp}/{label}/{arm}/run.json"
        for label in spec.get("labels", [])
        for arm in spec.get("arms", ["eon_ocineb", "eon_idimer"])
    ]


rule mint_eon_cell:
    """Materialize both eOn run dirs for one label (config.ini, endpoint
    cons, IDPP midpoint + tangent for the dimer arm)."""
    output:
        ocineb=_eon_results() + "/{label}/eon_ocineb/config.ini",
        idimer=_eon_results() + "/{label}/eon_idimer/config.ini",
    params:
        repo=_eon_repo,
        python=_eon_python,
        results=_eon_results(),
        endpoints=lambda wc: os.path.join(
            _eon_repo(), _eon_spec().get(
                "endpoints_dir", "bench_data/baker/endpoints-irc")),
        model=lambda wc: os.path.join(
            _eon_repo(), _eon_spec()["model_template"]),
        engine=lambda wc: _eon_spec()["engine_path"],
        images=lambda wc: int(_eon_spec().get("images", 18)),
        fmax=lambda wc: float(_eon_spec().get("converged_force", 0.0514221)),
        maxit=lambda wc: int(_eon_spec().get("max_iterations", 1000)),
    resources:
        tasks=1,
        cpus_per_task=1,
        mem_mb=8000,
        runtime=1800,
    shell:
        r"""
        {params.python} {params.repo}/bench/baselines/eon/mint_eon_baker.py \
            --endpoints-dir {params.endpoints} \
            --out-root {params.results} \
            --model-template '{params.model}' \
            --engine-path {params.engine} \
            --labels {wildcards.label} \
            --images {params.images} \
            --converged-force {params.fmax} \
            --max-iterations {params.maxit}
        """


rule run_eon_cell:
    """One eonclient run per (label, arm); results.dat parsed to run.json."""
    input:
        cfg=_eon_results() + "/{label}/{arm}/config.ini",
    output:
        json=_eon_results() + "/{label}/{arm}/run.json",
    params:
        repo=_eon_repo,
        python=_eon_python,
        eonclient=lambda wc: _eon_spec()["eonclient"],
        lib_dirs=lambda wc: ":".join(filter(None, [
            os.path.dirname(_eon_spec()["engine_path"]),
            _eon_spec().get("eon_lib_dirs", ""),
        ])),
    resources:
        tasks=1,
        cpus_per_task=1,
        mem_mb=config["resources"]["default_mem_mb"],
        runtime=config["resources"]["default_runtime"],
    shell:
        r"""
        {params.python} {params.repo}/bench/baselines/eon/run_eon_cell.py \
            --run-dir $(dirname {input.cfg}) \
            --eonclient {params.eonclient} \
            --lib-dirs '{params.lib_dirs}' \
            --json {output.json}
        """


rule eon_baseline_summary:
    """Collapse the per-cell records into one CSV."""
    input:
        eon_baseline_targets(),
    output:
        csv=_eon_results() + "/eon_summary.csv",
    run:
        import csv
        import json as _json

        rows = []
        for path in input:
            rec = _json.loads(open(path).read())
            parts = path.split("/")
            rec["label"], rec["arm"] = parts[-3], parts[-2]
            rows.append(rec)
        keys = ["label", "arm", "converged", "calls", "wall_s",
                "barrier_eV", "rc", "termination_reason_text"]
        with open(output.csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys,
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


rule all_eon:
    input:
        eon_baseline_targets(),
        (_eon_results() + "/eon_summary.csv") if _eon_spec() else [],
