# Mint per-system UMA AOTI packages as a workflow dependency.
#
# A .pt2 package traces the neighbour graph at one geometry, so it is only
# valid while the search stays inside that graph. --molecular-box L forces
# a complete graph out to 0.4*L, and a molecule that stretches past it
# aborts inside the compiled kernel with an index past the atom count.
# The cure is a wider box for the affected system.
#
# Expressing the mint as a rule is what makes that automatic: the package
# is an input of the cell that consumes it, so raising molecular_box for a
# system invalidates its package and Snakemake re-mints and re-runs it.
# Doing the same by hand needs a script to find the failures, a second to
# re-export, a third to delete the stale results, and every one of those
# steps has to be remembered in the right order.

import json
import os


def _repo(wc=None):
    return os.path.abspath(config["paths"]["repo"])


_UMA_CENSUS_CACHE = {}


def _uma_census():
    """label -> {charge, spin} from the campaign census, read once."""
    path = os.path.join(_repo(), _uma_spec()["census"])
    cached = _UMA_CENSUS_CACHE.get(path)
    if cached is None:
        with open(path) as handle:
            doc = json.load(handle)
        cached = {s["label"]: s for s in doc["systems"]}
        _UMA_CENSUS_CACHE[path] = cached
    return cached


def _uma_spec():
    return config.get("uma_packages", {}) or {}


def _uma_enabled():
    spec = _uma_spec()
    return bool(spec.get("out_dir")) and bool(spec.get("exporter"))


def _uma_out_dir():
    return os.path.join(_repo(), _uma_spec()["out_dir"])


def _uma_box(label):
    """Box edge for one label: the per-system override when present,
    otherwise the campaign default. Overrides are how a system that
    aborted at the default gets a wider graph without re-minting the
    whole set, which would slow every cell to fix a few."""
    spec = _uma_spec()
    overrides = spec.get("box_overrides", {}) or {}
    return float(overrides.get(label, spec.get("molecular_box", 25.0)))


rule mint_uma_package:
    """One AOTI package for one system. The geometry and charge/spin come
    from the campaign census, so this rule owns nothing the cells do not
    already declare."""
    output:
        pkg=os.path.join("{uma_out_dir}", "{label}.pt2"),
    params:
        repo=_repo,
        python=lambda wc: _uma_spec().get("python", "python3"),
        exporter=lambda wc: os.path.join(_repo(), _uma_spec()["exporter"]),
        geom=lambda wc: os.path.join(
            _repo(), _uma_spec()["geom_dir"], f"{wc.label}.xyz"),
        model=lambda wc: _uma_spec().get("model", "uma-s-1p1"),
        task=lambda wc: _uma_spec().get("task", "omol"),
        charge=lambda wc: int(_uma_census()[wc.label]["charge"]),
        spin=lambda wc: int(_uma_census()[wc.label]["spin"]),
        box=lambda wc: _uma_box(wc.label),
        # torch inductor invokes the compiler by plain name; the conda env
        # ships only the triplet-prefixed one, so a shim directory leads
        # PATH. Without it the export dies in InvalidCxxCompiler.
        shim=lambda wc: _uma_spec().get("compiler_shim", ""),
    resources:
        tasks=1,
        cpus_per_task=lambda wc: int(_uma_spec().get("mint_cpus", 16)),
        mem_mb=lambda wc: int(_uma_spec().get("mint_mem_mb", 120000)),
        runtime=lambda wc: int(_uma_spec().get("mint_runtime", 10800)),
    shell:
        r"""
        set -euo pipefail
        if [ -n "{params.shim}" ]; then export PATH="{params.shim}:$PATH"; fi
        {params.python} {params.exporter} \
            --model {params.model} \
            --atoms {params.geom} \
            --charge {params.charge} \
            --spin {params.spin} \
            --task {params.task} \
            --label {wildcards.label} \
            --out {output.pkg} \
            --molecular-box {params.box}
        test -s {output.pkg}
        """


def _uma_package_input(wc):
    """Package this cell needs, or nothing.

    Returns [] unless the campaign declares uma_packages AND the system
    has a census entry, so Baker campaigns that ship pre-built packages
    and non-UMA systems are untouched. A system absent from the census is
    not an error here: it simply has no package to build, and the cell
    fails on its own terms if it needed one.
    """
    if not _uma_enabled():
        return []
    label = getattr(wc, "system", None)
    if label is None:
        return []
    prefix = _uma_spec().get("label_prefix", "")
    if prefix and label.startswith(prefix):
        label = label[len(prefix):]
    if label not in _uma_census():
        return []
    return [os.path.join(_uma_out_dir(), f"{label}.pt2")]
