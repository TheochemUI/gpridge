# Verify or materialize the versioned Baker icFSM NEB endpoint set.
# Use the upstream-prepared aligned endpoints at
# {system}/initial/ipath_000.con (reactant) and
# {system}/initial/ipath_001.con (product). These endpoints come from
# the eOn pipeline that handles IRC derivation from the saved TS plus
# IRA permutation matching.

import os
import shutil
from pathlib import Path


def _baker_label(sysname, body):
    """Return the fixture label for a Baker NEB system."""
    if body.get("kind") != "neb":
        return None
    if body.get("baker_label"):
        return str(body["baker_label"])
    reactant = body.get("reactant")
    if not reactant:
        return None
    parent = Path(str(reactant)).parent.name
    return parent if parent else None


def _baker_systems():
    """Return Baker fixture labels referenced by NEB benchmark systems."""
    labels = []
    seen = set()
    keep_systems = set(config.get("restrict_systems") or config["systems"].keys())
    for sysname, body in config["systems"].items():
        if sysname not in keep_systems:
            continue
        label = _baker_label(sysname, body)
        if label is None or label in seen:
            continue
        seen.add(label)
        labels.append(label)
    return labels


# Sibling clone of nebmmf_repro on Elja. The IRA-aligned + IRC-
# derived endpoints live under {system}/initial/ipath_{000,001}.con.
_NEBMMF_ROOT = config.get(
    "nebmmf_repro_root",
    "/users/home/rog32/nebmmf_repro/eonRuns/resources/icFSM/baker",
)
_FIXTURES_DIR = config.get(
    "baker_fixtures_dir",
    os.path.join(config["paths"]["repo"], "bench_data", "baker", "endpoints"),
)


rule prep_baker_one:
    """Stage one Baker system's upstream-aligned endpoints into the
    versioned benchmark dataset. Simple file copy -- the IRC + IRA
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
