# Prepare Hermes dimer inputs from the JCTC 2025 SI zip
# (sella_si/{spin}s/{idx}.xyz; doi:10.1021/acs.jctc.5c00866). Each
# (spin, id) pair produces pos.con + direction.dat + params.bin under
# <repo>/../hermes_dimer_fixtures/{spin}/{id}/ so the run_one_trial
# dimer matrix can consume them without re-extracting per trial.
#
# Default hermes_displacement_root is empty: write_pos_con +
# write_direction from the zip. ChemPhysChem 10.1002/cphc.202500730
# is the prune paper, not this archive. An optional eOn
# MinModeExplorer tree may be passed as --displacement-root; gprd
# itself never uses --potential eon.
#
# The zip ships with gprd_zbl (sibling clone on elja); make_hermes_
# inputs.py is the cloned/adapted gprd_orchestrator helper.

import os


def _hermes_systems():
    """Hermes (spin, id) pairs declared as kind=dimer with hermes_*
    naming in config['systems']."""
    out = []
    for sysname, body in config["systems"].items():
        if sysname.startswith("hermes_") and body.get("kind") == "dimer":
            # sysname = hermes_<spin>_<idx>, e.g. hermes_singlet_016
            parts = sysname.split("_", 2)
            if len(parts) == 3:
                out.append((parts[1], parts[2]))
    return out


_HERMES_ZIP = config.get(
    "hermes_zip",
    "/users/home/rog32/gprd_zbl/data/sella_si_data.zip",
)
_PARAMS_TOML = config.get(
    "hermes_params_toml",
    config["paths"]["repo"] + "/bench_data/petmad/d016_params.toml",
)
_PARAMS_SCHEMA = config.get(
    "hermes_params_schema",
    config["paths"]["repo"] + "/schema/gprd_params.capnp",
)
_HERMES_FIXTURES = os.path.normpath(
    os.path.join(config["paths"]["repo"], "..", "hermes_dimer_fixtures")
)
_HERMES_DISPLACEMENT_ROOT = config.get("hermes_displacement_root", "")


def _displacement_root_flag():
    if not _HERMES_DISPLACEMENT_ROOT:
        return ""
    return f"--displacement-root {_HERMES_DISPLACEMENT_ROOT}"


rule prep_hermes_one:
    """Extract one (spin, id) pair from sella_si_data.zip into
    pos.con + direction.dat + params.bin."""
    input:
        zip      = ancient(_HERMES_ZIP),
        toml     = ancient(_PARAMS_TOML),
        schema   = ancient(_PARAMS_SCHEMA),
    output:
        pos      = _HERMES_FIXTURES + "/{spin}/{idx}/pos.con",
        orient   = _HERMES_FIXTURES + "/{spin}/{idx}/direction.dat",
        params   = _HERMES_FIXTURES + "/{spin}/{idx}/params.bin",
    log:
        _HERMES_FIXTURES + "/{spin}/{idx}/prepare.log",
    params:
        pixi_env = config["paths"]["pixi_env"],
        repo     = config["paths"]["repo"],
        displacement_root = _displacement_root_flag(),
    wildcard_constraints:
        spin = "singlet|doublet",
        idx  = r"\d{3}",
    shell:
        r"""
        ~/.pixi/bin/pixi run --manifest-path {params.repo}/pixi.toml \
            -e {params.pixi_env} \
            python workflow/scripts/make_hermes_inputs.py \
            --spin {wildcards.spin} --id {wildcards.idx} \
            --hermes-zip {input.zip} \
            --params-toml {input.toml} \
            --schema {input.schema} \
            {params.displacement_root} \
            --out-dir $(dirname {output.pos}) \
            > {log} 2>&1
        """


rule prep_hermes_all:
    """Materialise every Hermes fixture the matrix references."""
    input:
        [
            f"{_HERMES_FIXTURES}/{spin}/{idx}/pos.con"
            for spin, idx in _hermes_systems()
        ],
        [
            f"{_HERMES_FIXTURES}/{spin}/{idx}/direction.dat"
            for spin, idx in _hermes_systems()
        ],
        [
            f"{_HERMES_FIXTURES}/{spin}/{idx}/params.bin"
            for spin, idx in _hermes_systems()
        ],
