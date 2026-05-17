# Prepare Hermes ZBL dimer inputs from sella_si_data.zip. Each
# (spin, id) pair produces pos.con + direction.dat + params.bin under
# <repo>/../hermes_dimer_fixtures/{spin}/{id}/ so the run_one_trial
# dimer matrix can consume them as inputs without re-extracting per
# trial.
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
_PARAMS_TEMPLATE = config.get(
    "hermes_params_template",
    config["paths"]["repo"] + "/bench_data/petmad/d016_params.bin",
)
_HERMES_FIXTURES = os.path.normpath(
    os.path.join(config["paths"]["repo"], "..", "hermes_dimer_fixtures")
)


rule prep_hermes_one:
    """Extract one (spin, id) pair from sella_si_data.zip into
    pos.con + direction.dat + params.bin."""
    input:
        zip      = ancient(_HERMES_ZIP),
        template = ancient(_PARAMS_TEMPLATE),
    output:
        pos      = _HERMES_FIXTURES + "/{spin}/{idx}/pos.con",
        orient   = _HERMES_FIXTURES + "/{spin}/{idx}/direction.dat",
        params   = _HERMES_FIXTURES + "/{spin}/{idx}/params.bin",
    log:
        _HERMES_FIXTURES + "/{spin}/{idx}/prepare.log",
    params:
        pixi_env = config["paths"]["pixi_env"],
        repo     = config["paths"]["repo"],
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
            --params-template {input.template} \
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
