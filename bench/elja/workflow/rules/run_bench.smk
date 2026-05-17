# -*- mode: snakemake; -*-
"""Per-trial bench rule: runs gprd once for a (system, config, ranks, trial)
tuple and writes the parsed result to a JSON record."""

def _cfg_flags(wc):
    """Compose the gprd CLI flags for a config name. Values must be free of
    shell metacharacters; the wrapper word-splits on whitespace."""
    c = config["configs"][wc.cfg]
    parts = [
        "--uncertainty-mode", c["uncertainty_mode"],
        "--hyperparameter-mode", c["hyperparameter_mode"],
    ]
    parts.extend(c.get("flags", []))
    for p in parts:
        if any(ch in str(p) for ch in (" ", "'", '"', "\\")):
            raise ValueError(f"unsafe shell char in flag {p!r}")
    return " ".join(parts)


def _sys_args(wc):
    s = config["systems"][wc.system]
    repo = config["paths"]["repo"]
    parts = [
        "--pos",       f"{repo}/{s['pos']}",
        "--orient",    f"{repo}/{s['orient']}",
        "--config",    f"{repo}/{s['config_bin']}",
        "--potential", s["potential"],
        "--model",     f"{repo}/{s['model']}",
    ]
    return " ".join(parts)


rule run_one_trial:
    """One sbatch job: mpirun -np {ranks} gprd <flags>; parse log; write json."""
    output:
        log=config["paths"]["results"]
            + "/{system}/{cfg}/np{ranks}/trial{trial}/run.log",
        json=config["paths"]["results"]
            + "/{system}/{cfg}/np{ranks}/trial{trial}/run.json",
    params:
        cfg_flags=_cfg_flags,
        sys_args=_sys_args,
        repo=config["paths"]["repo"],
        build_dir=config["paths"]["build_dir"],
        pixi_env=config["paths"]["pixi_env"],
    resources:
        # sbatch reserves N tasks * 1 cpu on a single node; the
        # wrapper invokes mpirun -np N which uses PRRTE to launch
        # N MPI ranks reading the slurm allocation via env vars.
        # All ranks land on one node so ScaLAPACK's MPI_Allreduce
        # uses shared-memory transport (cross-node MPI was 300x
        # slower in the A/B sbatch smoke). libtorch is pinned
        # single-threaded per the determinism fix
        # (OMP_NUM_THREADS=1 in run_one.sh).
        tasks=lambda wc: int(wc.ranks),
        cpus_per_task=1,
        nodes=1,
        mem_mb=config["resources"]["default_mem_mb"],
        runtime=config["resources"]["default_runtime"],
        slurm_partition="any_cpu",
        # Force tasks onto one node so PRRTE sees a contiguous
        # allocation; nodes=1 is already in default-resources but
        # ntasks-per-node here makes the placement constraint hard.
        slurm_extra=lambda wc: f"'--nodes=1 --ntasks-per-node={int(wc.ranks)}'",
    shell:
        # The wrapper handles LD_LIBRARY_PATH (torch/metatensor/vesin),
        # OMP_NUM_THREADS pinning, mpirun launch, log parsing.
        r"""
        bash workflow/scripts/run_one.sh \
            --repo {params.repo} \
            --build-dir {params.build_dir} \
            --pixi-env {params.pixi_env} \
            --ranks {wildcards.ranks} \
            --system {wildcards.system} \
            --cfg {wildcards.cfg} \
            --trial {wildcards.trial} \
            --log {output.log} \
            --json {output.json} \
            --sys-args {params.sys_args:q} \
            --cfg-flags {params.cfg_flags:q}
        """
