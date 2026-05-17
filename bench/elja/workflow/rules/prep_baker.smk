# Convert Baker icFSM initial.xyz + ts.xyz to reactant.con + product.con
# under <repo>/../baker_neb_fixtures/{system}/ so the run_one_trial NEB
# matrix can consume them as inputs without re-preparing per trial.
#
# Inputs live in a sibling clone of nebmmf_repro on Elja (see README).
# The conversion fits each fragment into a 25 A cubic box, eOn convention.

import os
from pathlib import Path


def _baker_systems():
    """Return the list of Baker system names referenced as kind=neb in
    config['systems'] (prefix 'baker_')."""
    return [
        sysname[len("baker_"):]
        for sysname, body in config["systems"].items()
        if sysname.startswith("baker_") and body.get("kind") == "neb"
    ]


# Sibling clone of nebmmf_repro on Elja. Override via config if needed.
_NEBMMF_ROOT = config.get(
    "nebmmf_repro_root",
    "/users/home/rog32/nebmmf_repro/eonRuns/resources/icFSM/baker",
)
# Output fixtures relative to repo's parent dir (matches the system
# 'reactant'/'product' fields in config.yaml).
_FIXTURES_DIR = os.path.normpath(
    os.path.join(config["paths"]["repo"], "..", "baker_neb_fixtures")
)


rule prep_baker_one:
    """Convert a single Baker (initial.xyz, ts.xyz) pair to .con."""
    input:
        initial = ancient(_NEBMMF_ROOT + "/{sysname}/initial.xyz"),
        ts      = ancient(_NEBMMF_ROOT + "/{sysname}/ts.xyz"),
    output:
        reactant = _FIXTURES_DIR + "/{sysname}/reactant.con",
        product  = _FIXTURES_DIR + "/{sysname}/product.con",
    params:
        pixi_env = config["paths"]["pixi_env"],
        repo     = config["paths"]["repo"],
    run:
        # Run conversion via the same scalapack pixi env (ASE is
        # already there). One-shot, no MPI, no slurm overhead --
        # snakemake runs this as a local rule.
        import subprocess
        out_dir = os.path.dirname(output.reactant)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        pixi = os.path.expanduser("~/.pixi/bin/pixi")
        manifest = f"{params.repo}/pixi.toml"
        script = f'''
import ase.io, numpy as np
for src, dst in [("{input.initial}", "{output.reactant}"),
                 ("{input.ts}",      "{output.product}")]:
    a = ase.io.read(src)
    a.set_cell(np.eye(3) * 25.0)
    a.set_pbc(False)
    a.center()
    ase.io.write(dst, a, format="eon")
'''
        subprocess.run(
            [pixi, "run", "--manifest-path", manifest, "-e", params.pixi_env,
             "python", "-c", script],
            check=True,
        )


rule prep_baker_all:
    """Materialise all Baker fixtures the matrix references."""
    input:
        expand(_FIXTURES_DIR + "/{s}/reactant.con", s=_baker_systems()),
        expand(_FIXTURES_DIR + "/{s}/product.con", s=_baker_systems()),
