#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Generate the TOML key reference for gprn --config run.toml.

Sources, all read from the working tree:

* managers/io/TomlConfigLoader.cpp: every distinct key of a setIfPresent call
  is a key, and the rejectUnknownKeys allow-lists must name exactly those
  keys. A later call on the same key that only writes a related field is a
  side effect of that key, not a second option.
* schema/params.capnp: the field a key writes, its default and the flag named
  in its comment. Enum fields take their names from the wire schema.
* tests/data/config_enum_aliases.tsv: the legacy spellings that the loader
  tests against each canonical name.
* docs/cli_reference.md: the gprn rows of the mapped flags, taken in process
  from scripts/gen_cli_reference.py, supply the meaning and the flag default.
* docs/cli_overrides.toml, section [config.key."table.key"]: text that no
  source line carries, each entry with its reason and verify strings.

    python scripts/gen_config_reference.py --write   # rewrite the page
    python scripts/gen_config_reference.py --check   # exit 1 if stale

The check fails when a key is not documented, when the loader allow-list and
the parsed keys disagree, when the schema default of a key differs from the
default of its flag and no override records the difference, when a mapped
flag is missing from the gprn reference, or when the committed page differs
from the generated one.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_cli_reference as cli  # noqa: E402

ROOT = cli.ROOT
LOADER = ROOT / "managers" / "io" / "TomlConfigLoader.cpp"
SCHEMA = ROOT / "schema" / "params.capnp"
ALIASES = ROOT / "tests" / "data" / "config_enum_aliases.tsv"
PAGE = ROOT / "docs" / "orgmode" / "reference" / "config_keys.org"

# The loader's builder variables and the schema struct each one writes.
ROOT_BUILDERS = {"params": "InputParameters", "neb": "NebParams"}

# Schema fields that the loader reaches through a chained call the parser
# cannot follow: key path -> (struct, field).
SCHEMA_FIELD_OVERRIDES = {
    "band.convergence_force_norm": ("NebParams", "forceNorm"),
    "run.use_prune": ("Pruning", "usePrune"),
    "oracle.plugin.plugin_name": ("OraclePlugin", "pluginName"),
    "oracle.plugin.library_path": ("OraclePlugin", "libraryPath"),
    "oracle.plugin.params_path": ("OraclePlugin", "paramsPath"),
}

# Keys whose schema comment names no flag, or names one that the TOML key does
# not mirror. None means that no gprn flag sets the field. A tuple lists
# several flags.
FLAG_OVERRIDES = {
    "oracle.plugin.plugin_name": None,
    "oracle.plugin.library_path": "--potential-library",
    "oracle.plugin.params_path": "--potential-params",
    "band.max_inner_iter": "--neb-max-inner-iter",
    "band.convergence_force_norm": "--convergence-force-norm",
    "band.mmf.ci_stability_count": None,
    "gp.gp_sigma2": None,
    "gp.jitter_sigma2": None,
    "gp.noise_sigma2": None,
    "gp.max_iter": None,
    "gp.tol_func": "--gp-opt-tol",
    "gp.tol_sol": "--gp-opt-tol",
    "uncertainty.variance_arm": (
        "--use-psis-laplace",
        "--use-psis-deterministic",
        "--use-delta-method",
    ),
    "run.reactant": "--reactant",
    "run.product": "--product",
    "run.output": "--output",
    "run.con_output": "--write-con",
    "run.max_iterations": "--max-iterations",
    "run.converged_force": "--converged-force",
    "run.trace_band_history": "--trace-band-history",
    "run.trace_con_output": "--trace-con",
    "run.use_prune": "--use-prune",
    "run.gp_init": "--gp-init",
    "oracle.potential": "--potential",
    "oracle.metatomic.model": "--model",
    "oracle.metatomic.device": "--device",
    "oracle.metatomic.rotations": "--metatomic-rotations",
    "oracle.metatomic.so3_probe": "--metatomic-so3-probe",
    "oracle.metatomic.so3_policy": "--metatomic-so3-policy",
    "oracle.metatomic.uncertainty_threshold": "--metatomic-uncertainty",
    "linalg.training_product": "--training-product-library",
}

# Tables that hold sub-tables rather than keys of their own in the allow-list.
SUBTABLES = {"lbfgs", "mmf", "hssvd", "parameters", "metatomic"}

TOML_TYPES = {
    "bool": "bool",
    "double": "float",
    "int32_t": "integer",
    "int64_t": "integer",
    "uint32_t": "integer",
    "uint64_t": "integer",
    "std::string": "string",
}

# Cap'n Proto zero values for fields declared without '= value'.
ZERO_DEFAULTS = {"Bool": "false", "Text": '""'}
UNSET_WORDS = {"", "unset", "required", "none", "n/a", '""'}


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
        group = re.match(r"\s*(?:(\w+)\s*:\s*)?union\s*\{", line)
        if group or re.match(r"\s*enum \w+\s*\{", line):
            if group and group[1] and stack and stack[-1]:
                structs[stack[-1]][group[1]] = ("union", "", comment)
            stack.append("")
            continue
        if "}" in line and stack:
            stack.pop()
            continue
        m = re.match(r"\s*(\w+)\s+@\d+\s*:\s*([\w.()]+)\s*(?:=\s*([^;]+))?;", line)
        if m:
            owner = next((s for s in reversed(stack) if s), None)
            if owner:
                structs[owner][m.group(1)] = (
                    m.group(2),
                    (m.group(3) or "").strip(),
                    comment,
                )
    return structs


def schema_field_key(field: str) -> str:
    """Cap'n Proto field name as the TOML key that names it."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", field).lower()


def one_row_per_key(keys: list[Key]) -> list[Key]:
    """One catalogue row per TOML key.

    The loader may read a key twice so that setting it also turns on a
    related field. ``sidpp = true`` also sets the IDPP gate, and
    ``sidpp_geodesic = true`` also selects sequential IDPP. Those later
    calls are not new keys. Binding a key to the first setter of the
    later call would document it as the neighbour: ``band.sidpp`` would
    take ``idpp``'s default, schema field and flag, and
    ``band.sidpp_geodesic`` would take ``sidpp``'s. Keep the call whose
    setter names the key's own field.
    """
    grouped: dict[str, list[Key]] = {}
    order: list[str] = []
    for key in keys:
        if key.path not in grouped:
            order.append(key.path)
            grouped[key.path] = []
        grouped[key.path].append(key)
    chosen: list[Key] = []
    for path in order:
        calls = grouped[path]
        owners = [
            call
            for call in calls
            if call.field and schema_field_key(call.field) == call.name
        ]
        chosen.append(owners[0] if owners else calls[0])
    return chosen


def parse_set_if_present(text: str, structs) -> list[Key]:
    keys: list[Key] = []
    tables: dict[str, str] = {}
    builders: dict[str, str] = dict(ROOT_BUILDERS)
    token = re.compile(
        r"(?P<func>void populate\w+\()"
        r"|(?:const auto\*|if \(const auto\*)\s*(?P<tvar>\w+)\s*=\s*"
        r"tableAt\(\*?(?P<tparent>\w+),\s*\"(?P<tkey>\w+)\"\)"
        r"|auto (?P<bvar>\w+)\s*=\s*(?P<bparent>\w+)\.get(?P<bfield>\w+)\(\);"
        r"|setIfPresent<\s*(?P<type>[\w:]+)\s*>\(\s*\*(?P<svar>\w+),\s*"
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
                Key(
                    tables[m.group("svar")],
                    m.group("skey"),
                    m.group("type"),
                    field,
                    struct,
                )
            )
    return keys


def parse_allow_lists(text: str) -> dict[str, set[str]]:
    """Table path -> keys of each rejectUnknownKeys allow-list."""
    lists: dict[str, set[str]] = {}
    pattern = re.compile(
        r"rejectUnknownKeys\(\s*\*?\w+,\s*\{(?P<keys>[^}]*)\},\s*\"(?P<ctx>[\w.]*)\"\s*\)",
        re.S,
    )
    for m in pattern.finditer(text):
        names = set(re.findall(r'"(\w+)"', m.group("keys")))
        lists[m.group("ctx")] = names
    return lists


def enum_values(schema: str, keys, structs, problems) -> dict[str, list[str]]:
    """List wire names and their tested input spellings for each TOML key."""
    text = re.sub(r"#.*", "", schema)
    enums = {
        name: re.findall(r"\b(\w+)\s+@\d+\s*;", body)
        for name, body in re.findall(r"\benum\s+(\w+)\s*\{([^}]+)\}", text)
    }
    choices = {}
    for key in keys:
        entry = schema_entry(key, structs)
        if key.cpp_type == "std::string" and entry and entry[0] in enums:
            choices[key.path] = list(enums[entry[0]])

    for row in ALIASES.read_text(encoding="utf-8").splitlines():
        path, canonical, alias = row.split("\t")
        if canonical not in choices.get(path, ()):
            problems.add(f"{path}: {canonical} is not a wire enum name")
        elif alias in choices[path]:
            problems.add(f"{path}: duplicate enum spelling {alias}")
        else:
            choices[path].append(alias)
    return choices


def schema_entry(key: Key, structs):
    if key.path in SCHEMA_FIELD_OVERRIDES:
        struct, field = SCHEMA_FIELD_OVERRIDES[key.path]
    else:
        struct, field = key.struct, key.field
    if not struct or not field:
        return None
    return structs.get(struct, {}).get(field)


def schema_flag(key: Key, structs) -> str | None:
    field = schema_entry(key, structs)
    if not field:
        return None
    m = re.search(r"(--[a-z][\w-]*)", field[2])
    return m.group(1) if m else None


def squash(token: str) -> str:
    return re.sub(r"[-_\s]", "", token.strip('`" ')).lower()


def same_default(a: str, b: str) -> bool:
    """Whether two default spellings (schema and flag) denote the same value."""
    a, b = a.strip('`" '), b.strip('`" ')
    if a.lower() in UNSET_WORDS and b.lower() in UNSET_WORDS:
        return True
    try:
        return float(a) == float(b)
    except ValueError:
        return squash(a) == squash(b)


def toml_default(key: Key, entry, values: list[str]) -> tuple[str | None, str | None]:
    """The schema default as a TOML value, or (None, reason)."""
    if entry is None:
        return None, "no schema field"
    ctype, default, _ = entry
    if not default:
        default = ZERO_DEFAULTS.get(
            ctype, "0" if re.match(r"U?Int|Float", ctype) else ""
        )
        if not default:
            return None, f"the schema field of type {ctype} has no default"
    if default.startswith('"'):
        return default.strip('"'), None
    if values:
        match = [v for v in values if squash(v) == squash(default)]
        if not match:
            return None, f"schema default {default} is not a value the loader accepts"
        return match[0], None
    return default, None


def code(token: str) -> str:
    return f"`{token}`" if token and token not in {"unset", "required"} else token


class Problems(list):
    def add(self, text: str) -> None:
        self.append(text)


def build_rows(keys, structs, choices, ov, problems: Problems):
    ov_keys = ov.get("config", {}).get("key", {})
    paths = {k.path for k in keys}
    for path in ov_keys:
        if path not in paths:
            problems.add(
                f'{cli.OVERRIDES.name}: [config.key."{path}"] names a key that the loader no longer reads'
            )
    cli_problems: list[str] = []
    gprn_rows, _ = cli.build_gprn(ov, cli_problems)
    problems.extend(f"gen_cli_reference: {p}" for p in cli_problems)
    by_flag = {r.flag: r for r in gprn_rows}
    ov_desc = {**ov, "_flag_notes": cli.flag_notes(ov, "gprn")}

    rows: dict[str, list[tuple[str, str, str, str, str]]] = {}
    for key in keys:
        entry_ov = ov_keys.get(key.path, {})
        flags: tuple[str, ...]
        if key.path in FLAG_OVERRIDES:
            raw = FLAG_OVERRIDES[key.path]
            flags = (
                () if raw is None else ((raw,) if isinstance(raw, str) else tuple(raw))
            )
        else:
            guess = schema_flag(key, structs)
            flags = (guess,) if guess else ()
        for flag in flags:
            if flag not in by_flag:
                problems.add(f"{key.path}: flag {flag} is not a gprn flag")
        flags = tuple(f for f in flags if f in by_flag)

        values = choices.get(key.path, [])
        entry = schema_entry(key, structs)
        schema_value, why = toml_default(key, entry, values)

        ttype = entry_ov.get("type")
        if ttype is None:
            ttype = TOML_TYPES.get(key.cpp_type, key.cpp_type)
            if values:
                ttype = "string: " + ", ".join(f"`{v}`" for v in values)

        flag_default = by_flag[flags[0]].default.strip("`") if len(flags) == 1 else None
        if "default" in entry_ov:
            if not entry_ov.get("reason"):
                problems.add(f"{key.path}: an override of 'default' needs a 'reason'")
            default = entry_ov["default"]
        elif schema_value is None:
            problems.add(
                f"{key.path}: {why}; add default = ... and reason = ... to "
                f'[config.key."{key.path}"] in {cli.OVERRIDES.relative_to(ROOT)}'
            )
            continue
        else:
            default = (
                code(schema_value)
                if schema_value.lower() not in UNSET_WORDS
                else "unset"
            )
            if flag_default is not None and not same_default(
                schema_value, flag_default
            ):
                problems.add(
                    f"{key.path}: the schema default {schema_value!r} differs from the default {flag_default!r} of "
                    f"{flags[0]}. Record the effective default and the reason in "
                    f'[config.key."{key.path}"] in {cli.OVERRIDES.relative_to(ROOT)}'
                )
            if flag_default is not None and flag_default.lower() == "required":
                default = "required"

        if "meaning" in entry_ov:
            if not entry_ov.get("reason"):
                problems.add(f"{key.path}: an override of 'meaning' needs a 'reason'")
            meaning = entry_ov["meaning"]
        elif len(flags) == 1:
            row = by_flag[flags[0]]
            row_problems: list[str] = []
            meaning = cli.description(row, ov_desc, row_problems)
            problems.extend(row_problems)
        else:
            problems.add(
                f"{key.path}: no gprn flag and no meaning; add meaning = ... and reason = ... to "
                f'[config.key."{key.path}"] in {cli.OVERRIDES.relative_to(ROOT)}'
            )
            continue
        if "note" in entry_ov:
            meaning = f"{meaning} {entry_ov['note'].strip()}"
        if (
            len(flags) == 1
            and flag_default is not None
            and "default" in entry_ov
            and "meaning" not in entry_ov
            and not same_default(default, flag_default)
        ):
            meaning = f"{meaning} The flag default is {code(flag_default)}."

        flag_cell = ", ".join(f"`{f}`" for f in flags) if flags else "none"
        rows.setdefault(key.table, []).append(
            (key.name, ttype, flag_cell, default, meaning)
        )
    return rows


def check_allow_lists(keys, allow: dict[str, set[str]], problems: Problems) -> None:
    documented: dict[str, set[str]] = {}
    for key in keys:
        documented.setdefault(key.table, set()).add(key.name)
    for table, names in allow.items():
        leaves = names - SUBTABLES if table != "" else set()
        if table == "":
            continue
        if table == "oracle":
            leaves = {"potential"}
        got = documented.get(table, set())
        if leaves - got:
            problems.add(
                f"[{table}]: the loader allows {sorted(leaves - got)} but the parser found no setIfPresent for them"
            )
        if got - leaves:
            problems.add(
                f"[{table}]: setIfPresent reads {sorted(got - leaves)} but the allow-list omits them"
            )
    for table in documented:
        if table not in allow:
            problems.add(
                f"[{table}]: no rejectUnknownKeys allow-list found for this table"
            )


def doc_link(match: re.Match) -> str:
    label, target = match.group(1).strip(), match.group(2).strip()
    docname = target.lstrip("/")
    here = PAGE.parent.relative_to(ROOT / "docs" / "orgmode")
    rel = os.path.relpath(docname, here) if target.startswith("/") else docname
    return f"[[file:{rel}.org][{label}]]"


def org_cell(text: str) -> str:
    """Markdown table text to org table text."""
    text = text.replace("\\|", "/")
    text = re.sub(r"\{doc\}`([^<`]+?)\s*<([^>`]+)>`", doc_link, text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"[[\2][\1]]", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"*\1*", text)
    text = re.sub(r"(?<![\w`])(\w+(?:\.\w+)*)\\\*(\w+(?:\.\w+)*)", r"~\1*\2~", text)
    text = re.sub(r"`([^`]+)`", r"~\1~", text)
    text = re.sub(r"\\([<>*_\[\]()])", r"\1", text)
    return text.replace("|", "/")


INTRO = [
    "Every key that =gprn --config run.toml= reads, by table.",
    "Use this page to look a key up. "
    "For writing a file and for the order in which file and flags apply, "
    "see [[file:configuration.org][Configuration files]]; "
    "for the flag that mirrors a key, see the [[file:cli_reference_gprn.org][gprn command-line reference]].",
    "",
    "The loader applies the file first and the command line is parsed afterwards, "
    "so a flag on the command line replaces the file value.",
    "A key that is absent takes the schema default of its field, which is the Default column.",
    "For most keys it equals the default of the mapped flag; "
    "the Meaning column states where it differs.",
    "The loader rejects a key that this page does not list, and a value of the wrong type.",
    "An integer key also takes a whole float such as =7.0=; "
    "the loader rejects a fraction, an infinity, a NaN and a number outside the range of the key.",
    "Reading a TOML file needs a build with =-Duse_capnp=true=.",
    "",
    "=[oracle.parameters]= is not listed key by key.",
    "Its keys are the fields of the rgpot =PotentialConfig= schema in snake case, "
    "so =some_field= names the field =someField=.",
    "An unknown field is an error, and at most one union arm may be set.",
    "",
]


def render(rows) -> str:
    out = [
        "#+TITLE: TOML configuration keys",
        "#+OPTIONS: toc:nil todo:nil num:nil author:nil",
        "",
        "# This page is generated by scripts/gen_config_reference.py from",
        "# managers/io/TomlConfigLoader.cpp, schema/params.capnp, the gprn",
        "# reference rows of scripts/gen_cli_reference.py and docs/cli_overrides.toml.",
        "# Edit those and run: python scripts/gen_config_reference.py --write",
        "",
        *INTRO,
    ]
    for table, entries in rows.items():
        out.append(f"* ~[{table}]~")
        out.append("")
        out.append("| Key | Type | gprn flag | Default | Meaning |")
        out.append("|-----+------+-----------+---------+---------|")
        for name, ttype, flag, default, desc in entries:
            cells = [
                f"~{name}~",
                org_cell(ttype),
                org_cell(flag),
                org_cell(default),
                org_cell(desc),
            ]
            out.append("| " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def canonical_rows():
    """Read the same keys, types and defaults for the guide and catalogue."""
    problems = Problems()
    ov = cli.load_overrides()
    problems.extend(cli.verify_strings(ov))
    loader_text = LOADER.read_text(encoding="utf-8")
    schema = SCHEMA.read_text(encoding="utf-8")
    structs = parse_schema(schema)
    calls = parse_set_if_present(loader_text, structs)
    n_calls = loader_text.count("setIfPresent<")
    if len(calls) != n_calls:
        problems.add(
            f"parsed {len(calls)} keys from {n_calls} setIfPresent calls; extend parse_set_if_present for the new call shape"
        )
    keys = one_row_per_key(calls)
    check_allow_lists(keys, parse_allow_lists(loader_text), problems)
    choices = enum_values(schema, keys, structs, problems)
    rows = build_rows(keys, structs, choices, ov, problems)
    return keys, rows, problems


def generate() -> tuple[str, int, Problems]:
    keys, rows, problems = canonical_rows()
    return render(rows), len(keys), problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--write", action="store_true", help="rewrite the page (the default)"
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="fail instead of writing when the page is stale",
    )
    args = ap.parse_args()

    page, n_keys, problems = generate()
    if problems:
        print(
            "gen_config_reference: the sources and the overrides disagree:",
            file=sys.stderr,
        )
        print("\n".join(f"  {p}" for p in problems), file=sys.stderr)
        return 1
    if args.check:
        if not PAGE.exists() or PAGE.read_text(encoding="utf-8") != page:
            print(
                f"{PAGE.relative_to(ROOT)} is stale; run python scripts/gen_config_reference.py --write",
                file=sys.stderr,
            )
            return 1
        print(f"TOML key reference up to date ({n_keys} keys)")
        return 0
    PAGE.write_text(page)
    print(f"wrote {PAGE.relative_to(ROOT)} ({n_keys} keys)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
