# -*- mode: snakemake; -*-
"""Per-trial bench rule: runs gprd once for a (system, config, ranks, trial)
tuple and writes the parsed result to a JSON record."""

import os


def _repo_root(wc=None):
    # Configs carry ~-relative paths so they stay host-portable and free of
    # private home directories.
    return os.path.abspath(os.path.expanduser(config["paths"]["repo"]))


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


def _parity_flags(wc):
    """Compose optional fail-fast ceilings for parity-screened runs."""
    c = config["configs"][wc.cfg]
    parity = {}
    parity.update(config.get("parity", {}))
    parity.update(c.get("parity", {}))
    parity.update(config["systems"].get(wc.system, {}).get("parity", {}))
    mapping = [
        ("max_evals", "--max-evals"),
        ("max_accurate_calls", "--max-accurate-calls"),
        ("max_outer_iters", "--max-outer-iters"),
    ]
    parts = []
    for key, flag in mapping:
        if key not in parity or parity[key] is None:
            continue
        value = str(parity[key])
        if not value.isdigit():
            raise ValueError(f"parity {key!r} must be a non-negative integer")
        parts.extend([flag, value])
    if "max_internal_wall_s" in parity and parity["max_internal_wall_s"] is not None:
        value = str(parity["max_internal_wall_s"])
        float(value)
        parts.extend(["--max-internal-wall-s", value])
    if bool(parity.get("require_nonnegative_barriers", False)):
        parts.append("--require-nonnegative-barriers")
    return " ".join(parts)


def _nwchem_args(s):
    """Optional NWChem DFT/HF flags from the system dict (no model path)."""
    parts = []
    mapping = [
        ("nwchem_basis", "--nwchem-basis"),
        ("nwchem_theory", "--nwchem-theory"),
        ("nwchem_scf_type", "--nwchem-scf-type"),
        ("nwchem_dft_xc", "--nwchem-dft-xc"),
        ("nwchem_dft_energy_convergence", "--nwchem-dft-energy-convergence"),
        ("nwchem_charge", "--nwchem-charge"),
        ("nwchem_multiplicity", "--nwchem-multiplicity"),
        ("nwchem_scf_thresh", "--nwchem-scf-thresh"),
        ("nwchem_maxiter", "--nwchem-maxiter"),
    ]
    for key, flag in mapping:
        if key not in s or s[key] is None or s[key] == "":
            continue
        parts.extend([flag, str(s[key])])
    return parts


def _sys_args(wc):
    """Build the binary-specific CLI args for `system`. The kind field
    (dimer | neb) dispatches between gprd and gprn shapes."""
    s = config["systems"][wc.system]
    repo = _repo_root()
    kind = s.get("kind", "dimer")
    potential = s.get("potential", "metatomic")
    if kind == "dimer":
        parts = [
            "--pos",       f"{repo}/{s['pos']}",
            "--orient",    f"{repo}/{s['orient']}",
            "--config",    f"{repo}/{s['config_bin']}",
            "--potential", potential,
        ]
        if "model" in s and s["model"]:
            parts.extend(["--model", f"{repo}/{s['model']}"])
        elif potential == "metatomic":
            raise ValueError(
                f"system {wc.system!r}: metatomic requires model path")
        if "convergence_force_norm" in s:
            parts.extend(["--convergence-force-norm",
                          str(s["convergence_force_norm"])])
        parts.extend(_nwchem_args(s))
    elif kind == "neb":
        parts = [
            "--reactant",        f"{repo}/{s['reactant']}",
            "--product",         f"{repo}/{s['product']}",
            "--nimages",         str(s.get("nimages", 18)),
            "--converged-force", str(s.get("converged_force", 0.0514221)),
            "--max-iterations",  str(s.get("max_iterations", 1000)),
            "--climbing-image",  "true",
            "--idpp",            str(s.get("idpp", True)).lower(),
            "--sidpp",           str(s.get("sidpp", True)).lower(),
            "--sidpp-geodesic",  str(s.get("sidpp_geodesic", False)).lower(),
            "--geometric-spring", str(s.get("geometric_spring", False)).lower(),
            "--use-mmf",         str(s.get("use_mmf", True)).lower(),
            "--potential",       potential,
        ]
        if "model" in s and s["model"]:
            parts.extend(["--model", f"{repo}/{s['model']}"])
        elif potential == "metatomic":
            raise ValueError(
                f"system {wc.system!r}: metatomic requires model path")
        if "spring_constant" in s:
            parts.extend(["--spring-constant", str(s["spring_constant"])])
        if "spring_constant_min" in s:
            parts.extend(["--spring-constant-min",
                          str(s["spring_constant_min"])])
        parts.extend(_nwchem_args(s))
    else:
        raise ValueError(f"system {wc.system!r}: unknown kind {kind!r}")
    return " ".join(parts)


def _nwchemc_library(wc):
    """`NWCHEMC_LIBRARY=<path>` prefix for the runner, or empty.

    The in-process NWChem oracle is a shared library the campaign has to name,
    so it lives in the campaign config rather than in the submitting shell's
    environment. Empty for the MLIP campaigns, which carry no oracle library.
    """
    path = config.get("paths", {}).get("nwchemc_library", "")
    if not path:
        return ""
    return "NWCHEMC_LIBRARY=" + os.path.expanduser(str(path))


def _bin_name(wc):
    s = config["systems"][wc.system]
    return "gprn" if s.get("kind") == "neb" else "gprd"


def _bin_path(wc):
    return os.path.join(_repo_root(), config["paths"]["build_dir"], _bin_name(wc))


def _tracked_bin_input(wc):
    path = _bin_path(wc)
    return path if os.path.exists(path) else []


def _suite_slot(wc, kind):
    return suite_slot(config, wc.system, kind)


rule run_one_trial:
    """One sbatch job: mpirun -np {ranks} {gprd|gprn} <flags>; parse log; write json.

    System fixtures (Baker .con pairs, PET-MAD d016 .con/.bin) are
    expected to exist on the run host before invoking the matrix.
    Run `pixi run prep-baker` first for the Baker NEB set; PET-MAD
    d016 ships in the gpr_optim repo at bench_data/petmad/."""
    output:
        log=config["paths"]["results"]
            + "/{system}/{cfg}/np{ranks}/trial{trial}/run.log",
        json=config["paths"]["results"]
            + "/{system}/{cfg}/np{ranks}/trial{trial}/run.json",
    benchmark:
        config["paths"]["results"]
            + "/{system}/{cfg}/np{ranks}/trial{trial}/benchmark.tsv"
    input:
        runner="workflow/scripts/run_one.sh",
        binary=_tracked_bin_input,
    params:
        cfg_flags=_cfg_flags,
        parity_flags=_parity_flags,
        sys_args=_sys_args,
        bin_name=_bin_name,
        repo=_repo_root,
        build_dir=config["paths"]["build_dir"],
        pixi_env=config["paths"]["pixi_env"],
        nwchemc_library=_nwchemc_library,
    resources:
        # Keep all ranks on one node so MPI collectives stay inside
        # shared-memory transport for these small dense GP matrices.
        # The wrapper pins libtorch to one thread per rank.
        tasks=lambda wc: int(wc.ranks),
        cpus_per_task=1,
        nodes=1,
        mem_mb=config["resources"]["default_mem_mb"],
        runtime=config["resources"]["default_runtime"],
        dimer_slots=lambda wc: _suite_slot(wc, "dimer"),
        neb_slots=lambda wc: _suite_slot(wc, "neb"),
        slurm_partition="any_cpu",
    shell:
        # The wrapper handles LD_LIBRARY_PATH (torch/metatensor/vesin),
        # OMP_NUM_THREADS pinning, mpirun launch, log parsing.
        r"""
        {params.nwchemc_library} bash {input.runner} \
            --repo {params.repo} \
            --build-dir {params.build_dir} \
            --pixi-env {params.pixi_env} \
            --bin-name {params.bin_name} \
            --ranks {wildcards.ranks} \
            --system {wildcards.system} \
            --cfg {wildcards.cfg} \
            --trial {wildcards.trial} \
            --log {output.log} \
            --json {output.json} \
            --sys-args {params.sys_args:q} \
            --cfg-flags {params.cfg_flags:q} {params.parity_flags}
        """
