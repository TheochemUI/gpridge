#!/usr/bin/env python3
"""Generate the TOML configuration key reference for gprn --config run.toml.

The key list comes from the setIfPresent calls in
managers/io/TomlConfigLoader.cpp, so a key the loader reads cannot be left
out. For each key the script resolves the Cap'n Proto field the setter
writes (schema/params.capnp), the gprn flag that field mirrors, and that
flag's row in docs/cli_reference.md, which supplies the default and the
meaning. Keys with no gprn flag carry their meaning in NO_FLAG below.

    python scripts/gen_config_reference.py          # rewrite the page
    python scripts/gen_config_reference.py --check  # exit 1 if stale

The check fails when a key has neither a flag nor an entry in NO_FLAG, when
a mapped flag is missing from docs/cli_reference.md, or when the committed
page differs from the generated one.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOADER = ROOT / "managers" / "io" / "TomlConfigLoader.cpp"
SCHEMA = ROOT / "schema" / "params.capnp"
CLI_REF = ROOT / "docs" / "cli_reference.md"
PAGE = ROOT / "docs" / "orgmode" / "reference" / "config_keys.org"

# The loader's builder variables and the schema struct each one writes.
ROOT_BUILDERS = {"params": "InputParameters", "neb": "NebParams"}

# Keys whose schema comment names no flag, or names one that the TOML key
# does not mirror. Values are gprn flags.
FLAG_OVERRIDES = {
    "band.max_inner_iter": "--neb-max-inner-iter",
    "band.convergence_force_norm": "--convergence-force-norm",
    "gp.gp_sigma2": None,
    "gp.jitter_sigma2": None,
    "gp.noise_sigma2": None,
    "gp.max_iter": None,
    "gp.tol_func": None,
    "gp.tol_sol": None,
    "band.mmf.ci_stability_count": None,
    "uncertainty.variance_arm": None,
    "run.reactant": "--reactant",
    "run.product": "--product",
    "run.output": "--output",
    "run.con_output": "--write-con",
    "run.max_iterations": "--max-iterations",
    "run.converged_force": "--converged-force",
    "run.trace_band_history": "--trace-band-history",
    "run.trace_con_output": "--trace-con",
    "run.use_prune": "--use-prune",
    "oracle.potential": "--potential",
    "oracle.metatomic.model": "--model",
    "oracle.metatomic.device": "--device",
    "oracle.metatomic.rotations": "--metatomic-rotations",
    "oracle.metatomic.so3_probe": "--metatomic-so3-probe",
    "oracle.metatomic.so3_policy": "--metatomic-so3-policy",
    "oracle.metatomic.uncertainty_threshold": "--metatomic-uncertainty",
    "linalg.training_product": "--training-product-library",
}

# Meaning and default of keys that no gprn flag mirrors.
NO_FLAG = {
    "gp.gp_sigma2": (
        "1e-4",
        "Covariance noise variance of the GP initialization. Applied when "
        "present, including an explicit zero.",
    ),
    "gp.jitter_sigma2": (
        "1e-4",
        "Relative diagonal jitter (nugget) of the GP initialization. Applied "
        "when present, including an explicit zero.",
    ),
    "gp.noise_sigma2": (
        "1e-4",
        "Gaussian likelihood noise variance of the GP initialization; the "
        "hyperparameter optimizer keeps it fixed. Applied when present.",
    ),
    "gp.max_iter": (
        "400",
        "Iteration limit of the hyperparameter optimizer. Applied when "
        "present.",
    ),
    "gp.tol_func": (
        "`--gp-opt-tol`",
        "Function tolerance of the hyperparameter optimizer. An explicit "
        "`--gp-opt-tol` replaces it.",
    ),
    "gp.tol_sol": (
        "`--gp-opt-tol`",
        "Solution tolerance of the hyperparameter optimizer. An explicit "
        "`--gp-opt-tol` replaces it.",
    ),
    "band.mmf.ci_stability_count": (
        "5",
        "Stored in the schema field `NebMmf.ciStabilityCount`. gprn does not "
        "read this field; the key is accepted for wire compatibility.",
    ),
    "uncertainty.variance_arm": (
        "`psis-deterministic`",
        "Variance arm of the Laplace posterior: `psis-deterministic`, "
        "`psis` (random draws; also `psis-random`), `delta` (also "
        "`delta-method`) or `none`. Replaces the `--use-psis-laplace`, "
        "`--use-psis-deterministic` and `--use-delta-method` triplet.",
    ),
}


@dataclass
class Key:
    table: str
    name: str
    cpp_type: str
    field: str | None
    struct: str | None

    @property
    def path(self) -> str:
        return f"{self.table}.{self.name}"


TOML_TYPES = {
    "bool": "bool",
    "double": "float",
    "int32_t": "integer",
    "int64_t": "integer",
    "uint32_t": "integer",
    "uint64_t": "integer",
    "std::string": "string",
}


def parse_schema(text: str) -> dict[str, dict[str, tuple[str, str, str]]]:
    """struct name -> field -> (type, default, trailing comment)."""
    structs: dict[str, dict[str, tuple[str, str, str]]] = {}
    stack: list[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0]
        comment = raw.split("#", 1)[1].strip() if "#" in raw else ""
        m = re.match(r"\s*struct (\w+)\s*\{", line)
        if m:
            stack.append(m.group(1))
            structs.setdefault(m.group(1), {})
            continue
        if re.match(r"\s*(\w+\s*:)?union\s*\{|\s*enum \w+\s*\{", line):
            stack.append("")
            continue
        if "}" in line and stack:
            stack.pop()
            continue
        m = re.match(
            r"\s*(\w+)\s+@\d+\s*:\s*([\w.()]+)\s*(?:=\s*([^;]+))?;", line
        )
        if m:
            owner = next((s for s in reversed(stack) if s), None)
            if owner:
                structs[owner][m.group(1)] = (
                    m.group(2),
                    (m.group(3) or "").strip(),
                    comment,
                )
    return structs


def parse_loader(text: str, structs) -> list[Key]:
    keys: list[Key] = []
    tables: dict[str, str] = {}
    builders: dict[str, str] = dict(ROOT_BUILDERS)
    token = re.compile(
        r"(?P<func>void populate\w+\()"
        r"|(?:const auto\*|if \(const auto\*)\s*(?P<tvar>\w+)\s*=\s*"
        r"tableAt\(\*?(?P<tparent>\w+),\s*\"(?P<tkey>\w+)\"\)"
        r"|auto (?P<bvar>\w+)\s*=\s*(?P<bparent>\w+)\.get(?P<bfield>\w+)\(\);"
        r"|setIfPresent<(?P<type>[\w:]+)>\(\s*\*(?P<svar>\w+),\s*"
        r"\"(?P<skey>\w+)\",(?P<body>.*?)\}\);",
        re.S,
    )
    for m in token.finditer(text):
        if m.group("func"):
            tables = {"root": ""}
            builders = dict(ROOT_BUILDERS)
        elif m.group("tvar"):
            parent = tables[m.group("tparent")]
            tables[m.group("tvar")] = (
                f"{parent}.{m.group('tkey')}" if parent else m.group("tkey")
            )
        elif m.group("bvar"):
            parent = builders.get(m.group("bparent"))
            name = m.group("bfield")
            name = name[0].lower() + name[1:]
            if parent and name in structs.get(parent, {}):
                builders[m.group("bvar")] = structs[parent][name][0]
        else:
            setter = re.search(r"(\w+)\.(?:get\w+\(\)\.)?set(\w+)\(", m.group("body"))
            field = struct = None
            if setter:
                struct = builders.get(setter.group(1))
                field = setter.group(2)[0].lower() + setter.group(2)[1:]
            keys.append(
                Key(tables[m.group("svar")], m.group("skey"), m.group("type"),
                    field, struct)
            )
    return keys


def parse_cli_reference(text: str) -> dict[str, tuple[str, str]]:
    """flag -> (default, description) from the gprn reference tables."""
    rows: dict[str, tuple[str, str]] = {}
    for line in text.splitlines():
        if not line.startswith("| `--"):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
        if len(cells) < 4:
            continue
        for flag in re.findall(r"`(--[A-Za-z][\w-]*)", cells[0]):
            rows.setdefault(flag, (cells[2], cells[3]))
    return rows


def enum_values(text: str, path: str) -> list[str]:
    """String values accepted by the parse function that names this key."""
    marker = f'"Unknown {path}: "'
    for body in re.findall(r"^\{\n(.*?)^\}", text, re.S | re.M):
        if marker in body:
            values = re.findall(r'\b(?:s|value) == "([^"]+)"', body)
            return list(dict.fromkeys(values))
    return []


def schema_flag(key: Key, structs) -> str | None:
    if not key.struct or not key.field:
        return None
    field = structs.get(key.struct, {}).get(key.field)
    if not field:
        return None
    m = re.search(r"(--[a-z][\w-]*)", field[2])
    return m.group(1) if m else None


def build_rows(keys, structs, cli, loader_text):
    rows: dict[str, list[tuple[str, str, str, str, str]]] = {}
    errors: list[str] = []
    for key in keys:
        if key.path in FLAG_OVERRIDES:
            flag = FLAG_OVERRIDES[key.path]
        else:
            flag = schema_flag(key, structs)
        ttype = TOML_TYPES.get(key.cpp_type, key.cpp_type)
        values = enum_values(loader_text, key.path)
        if values:
            ttype = "string: " + ", ".join(f"`{v}`" for v in values)
        if flag:
            if flag not in cli:
                errors.append(
                    f"{key.path}: flag {flag} is not in docs/cli_reference.md"
                )
                continue
            default, desc = cli[flag]
            flag_cell = f"`{flag}`"
        elif key.path in NO_FLAG:
            default, desc = NO_FLAG[key.path]
            flag_cell = "none"
        else:
            errors.append(
                f"{key.path}: no gprn flag and no NO_FLAG entry; document it "
                "in scripts/gen_config_reference.py"
            )
            continue
        rows.setdefault(key.table, []).append(
            (key.name, ttype, flag_cell, default, desc)
        )
    return rows, errors


def org_cell(text: str) -> str:
    """Markdown table text -> org table text."""
    text = text.replace("\\|", "/")
    # MyST {doc}`label <page>` roles name pages beside this one.
    text = re.sub(r"\{doc\}`([^<`]+?)\s*<([^>`]+)>`", r"[[file:\2.org][\1]]", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"[[\2][\1]]", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"*\1*", text)
    text = re.sub(r"`([^`]+)`", r"~\1~", text)
    return text.replace("|", "/")


def render(rows) -> str:
    out = [
        "#+TITLE: TOML configuration keys",
        "#+OPTIONS: toc:nil todo:nil num:nil author:nil",
        "",
        "# This page is generated by scripts/gen_config_reference.py from",
        "# managers/io/TomlConfigLoader.cpp, schema/params.capnp and",
        "# docs/cli_reference.md. Edit those and rerun the script.",
        "",
        "Every key that =gprn --config run.toml= reads, by table.",
        "A key that is absent keeps the default of its gprn flag, given in the"
        " Default column, and an explicit flag on the command line overrides"
        " the file value (see [[file:configuration.org][Configuration files]]).",
        "The loader rejects keys it does not list here and values of the wrong type.",
        "An integer key also takes a whole float such as =7.0=.",
        "The loader rejects a fraction, an infinity, a NaN or a number outside the range of the key.",
        "Reading a TOML file needs a build with =use_capnp=true=.",
        "",
        "=[oracle.parameters]= is not listed key by key: its keys are the"
        " fields of the rgpot =PotentialConfig= schema in snake case, and an"
        " unknown field is an error.",
        "",
    ]
    for table, entries in rows.items():
        out.append(f"* ~[{table}]~")
        out.append("")
        out.append("| Key | Type | gprn flag | Default | Meaning |")
        out.append("|-----+------+-----------+---------+---------|")
        for name, ttype, flag, default, desc in entries:
            cells = [f"~{name}~", org_cell(ttype), org_cell(flag),
                     org_cell(default), org_cell(desc)]
            out.append("| " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="fail instead of writing when the page is stale")
    args = ap.parse_args()

    loader_text = LOADER.read_text()
    structs = parse_schema(SCHEMA.read_text())
    keys = parse_loader(loader_text, structs)
    n_calls = loader_text.count("setIfPresent<")
    errors: list[str] = []
    if len(keys) != n_calls:
        errors.append(
            f"parsed {len(keys)} keys from {n_calls} setIfPresent calls; "
            "extend parse_loader for the new call shape"
        )
    rows, row_errors = build_rows(keys, structs,
                                  parse_cli_reference(CLI_REF.read_text()),
                                  loader_text)
    errors += row_errors
    page = render(rows) + "\n"
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    if args.check:
        if not PAGE.exists() or PAGE.read_text() != page:
            print(f"{PAGE.relative_to(ROOT)} is stale; run "
                  "python scripts/gen_config_reference.py", file=sys.stderr)
            return 1
        print(f"{len(keys)} TOML keys documented")
        return 0
    PAGE.write_text(page)
    print(f"wrote {PAGE.relative_to(ROOT)} ({len(keys)} keys)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
