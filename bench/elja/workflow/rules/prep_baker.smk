# Stage Baker icFSM NEB fixtures from a sibling nebmmf_repro clone.
# Use the upstream-prepared aligned endpoints at
# {system}/initial/ipath_000.con (reactant) and
# {system}/initial/ipath_001.con (product). These were produced by
# the eOn pipeline that handles IRC derivation from the saved TS
# plus IRA permutation matching (see gprd_orchestrator/workflow/
# rules/prepare_neb.smk and eon_orchestrator/workflow/rules/
# align_endpoints.smk for the upstream prep).
#
# A previous version of this rule converted raw initial.xyz +
# ts.xyz from the same directory; that was wrong on TWO counts:
#   1. ts.xyz is the saddle, not the product -- using it as
#      product.con asks NEB to find a saddle BETWEEN the reactant
#      and the actual saddle (meaningless).
#   2. raw XYZ pairs have no atom-permutation matching across
#      bond rearrangements, breaking the NEB linear interpolation.
# All baker_* sweeps run before this commit's fixture refresh are
# invalid as a result.

import os
import shutil
from pathlib import Path


def _baker_systems():
    """Return the list of Baker system names referenced as kind=neb in
    config['systems'] (prefix 'baker_')."""
    return [
        sysname[len("baker_"):]
        for sysname, body in config["systems"].items()
        if sysname.startswith("baker_") and body.get("kind") == "neb"
    ]


# Sibling clone of nebmmf_repro on Elja. The IRA-aligned + IRC-
# derived endpoints live under {system}/initial/ipath_{000,001}.con.
_NEBMMF_ROOT = config.get(
    "nebmmf_repro_root",
    "/users/home/rog32/nebmmf_repro/eonRuns/resources/icFSM/baker",
)
_FIXTURES_DIR = os.path.normpath(
    os.path.join(config["paths"]["repo"], "..", "baker_neb_fixtures")
)


rule prep_baker_one:
    """Stage one Baker system's upstream-aligned endpoints into the
    bench/elja fixtures dir. Simple file copy -- the IRC + IRA
    alignment was already done upstream that produced ipath_*.con."""
    input:
        reactant_src = ancient(_NEBMMF_ROOT + "/{sysname}/initial/ipath_000.con"),
        product_src  = ancient(_NEBMMF_ROOT + "/{sysname}/initial/ipath_001.con"),
    output:
        reactant = _FIXTURES_DIR + "/{sysname}/reactant.con",
        product  = _FIXTURES_DIR + "/{sysname}/product.con",
    run:
        Path(os.path.dirname(output.reactant)).mkdir(parents=True, exist_ok=True)
        shutil.copy2(input.reactant_src, output.reactant)
        shutil.copy2(input.product_src, output.product)


rule prep_baker_all:
    """Materialise all Baker fixtures the matrix references."""
    input:
        expand(_FIXTURES_DIR + "/{s}/reactant.con", s=_baker_systems()),
        expand(_FIXTURES_DIR + "/{s}/product.con", s=_baker_systems()),
