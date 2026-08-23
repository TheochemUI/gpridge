# FSM-RIC baseline on the same potential as the GP-NEB matrix, and the
# cost for each method to reach the guess FSM actually hands over.
#
# The published FSM totals price a saddle guess produced under that
# paper's own accounting. Comparing them against an oracle-call count
# taken to a force tolerance compares two different products, so this
# runs FSM-RIC here, counts every calculator invocation, and reports
# both the cost to the guess and the cost to convergence.

import os


def _fsm_labels():
    """Baker labels the FSM baseline covers, from the same matrix."""
    explicit = config.get("fsm_guess", {}).get("labels")
    if explicit:
        return list(explicit)
    return _baker_systems()


_FSM_CFG = config.get("fsm_guess", {})
_FSM_RESULTS = _FSM_CFG.get(
    "results", os.path.join(config["paths"]["results"], "fsm_ric")
)
_FSM_REPORT = _FSM_CFG.get("report", config["paths"]["results"])
_GP_TRACE_ROOT = _FSM_CFG.get(
    "gp_trace_root", os.path.join(config["paths"]["results"], "gp_uma")
)
_FSM_DRIVER = _FSM_CFG.get(
    "driver",
    os.path.join(config["paths"]["repo"], "bench", "baselines", "uma_baker24_fsm_ric.py"),
)
_FSM_PY = _FSM_CFG.get("python", "python3")
_FSM_MODEL = _FSM_CFG.get("model", "uma-s-1p1")
_FSM_TASK = _FSM_CFG.get("task", "omol")
# The tolerance is the matrix tolerance; the comparison is void if the
# two methods are converged to different force cuts.
_FSM_FMAX = _FSM_CFG.get("fmax", 0.0514221)


rule fsm_baseline_one:
    """FSM-RIC plus a minimum-mode refine for one Baker label.

    Writes summary.json (wrapper call counts, converged force) and
    dimer_opt.log, whose step 0 is the force at the FSM guess."""
    output:
        summary=_FSM_RESULTS + "/{label}/summary.json",
        dimer_log=_FSM_RESULTS + "/{label}/dimer_opt.log",
    input:
        driver=_FSM_DRIVER,
    params:
        cell=lambda wc: os.path.join(_FSM_RESULTS, wc.label),
        py=_FSM_PY,
        model=_FSM_MODEL,
        task=_FSM_TASK,
        fmax=_FSM_FMAX,
    resources:
        tasks=1,
        cpus_per_task=_FSM_CFG.get("cpus", 8),
        nodes=1,
        mem_mb=_FSM_CFG.get("mem_mb", 32000),
        runtime=_FSM_CFG.get("runtime", config["resources"]["default_runtime"]),
        slurm_partition=_FSM_CFG.get("partition", "any_cpu"),
    shell:
        "mkdir -p {params.cell} && "
        "{params.py} {input.driver} {params.cell} "
        "--model {params.model} --task {params.task} --fmax {params.fmax}"


rule fsm_guess_table:
    """Join the FSM costs with the GP-NEB cost to the same guess force."""
    output:
        csv=_FSM_REPORT + "/fsm_guess_comparison.csv",
        summary=_FSM_REPORT + "/fsm_guess_summary.json",
    input:
        script="workflow/scripts/fsm_guess.py",
        summaries=expand(_FSM_RESULTS + "/{label}/summary.json", label=_fsm_labels()),
    params:
        fsm_root=_FSM_RESULTS,
        gp_root=_GP_TRACE_ROOT,
    shell:
        "python3 {input.script} --fsm-root {params.fsm_root} "
        "--gp-root {params.gp_root} --out-csv {output.csv} "
        "--out-json {output.summary}"


rule fsm_guess_all:
    """Every FSM baseline cell plus the joined comparison."""
    input:
        rules.fsm_guess_table.output,
