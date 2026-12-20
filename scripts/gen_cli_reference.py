#!/usr/bin/env python3
"""Generate the gprn and gprd command-line reference pages from the sources.

Writes docs/cli_reference.md (gprn) and docs/cli_reference_gprd.md (gprd).
Run ``--write`` to regenerate and ``--check`` to fail (exit 1) when a
committed page differs from what the sources produce.

Sources of truth
----------------
gprn  ``kFlagDocs`` in drivers/gprn/FlagDocs.h (group, flag spelling,
      description, ``#ifdef`` condition), the option registrations in
      ``parseCli`` in drivers/gprn/Cli.cpp (value type, setter), and the
      ``CliArgs`` member initialisers in drivers/gprn/Gprn.h (default).
gprd  the ``Argum::Option`` chains in drivers/gprd/Cli.cpp (argument name,
      help text, handler) and ``CliArgs`` in drivers/gprd/Gprd.h (default);
      the shared potential options come from gpr/cli/PotentialOptions.h.
Both  hand-written text lives in docs/cli_overrides.toml, never in the
      generated pages.

Checks run by ``--check`` (and ``--write``, before it writes)
-------------------------------------------------------------
* every registered gprn flag has exactly one ``kFlagDocs`` row, and the
  reverse;
* a default stated in the help text ("Default 8") agrees with the
  ``CliArgs`` initialiser, or the overrides file records why not;
* every gprd option has a non-empty help text that says more than its flag
  name, or the overrides file supplies a description;
* every override names a flag that exists, and every ``verify`` string in it
  is still present in the named source file;
* when ``builddir/gprn`` and ``builddir/gprd`` exist (or ``--build-dir``
  names another build tree), the flag set and every ``kFlagDocs`` row of the
  built ``gprn --help``, the flag set of ``gprd --help``, and the defaults
  against ``gprn --dump-cli-args`` agree with the sources. Without a build
  tree this step is skipped silently.

The script uses only the Python standard library (3.11 or newer, for
``tomllib``) so that CI can run it without the pixi environment.
"""

from __future__ import annotations

import argparse
import difflib
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cxxscan as cx  # noqa: E402

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    sys.exit("gen_cli_reference.py needs Python 3.11 or newer (tomllib)")

ROOT = Path(__file__).resolve().parents[1]
GPRN_DIR = ROOT / "drivers" / "gprn"
GPRD_DIR = ROOT / "drivers" / "gprd"
# gprn: parseCli, printGroupedHelp and dumpCliArgs; the kFlagDocs table; CliArgs.
GPRN_CLI = GPRN_DIR / "Cli.cpp"
GPRN_FLAGDOCS = GPRN_DIR / "FlagDocs.h"
GPRN_H = GPRN_DIR / "Gprn.h"
# gprd: parseCli with the Argum::Option chains; CliArgs.
GPRD_CLI = GPRD_DIR / "Cli.cpp"
GPRD_H = GPRD_DIR / "Gprd.h"
GPRN_CLI_NAME = GPRN_CLI.relative_to(ROOT).as_posix()
GPRN_FLAGDOCS_NAME = GPRN_FLAGDOCS.relative_to(ROOT).as_posix()
GPRD_CLI_NAME = GPRD_CLI.relative_to(ROOT).as_posix()
POTENTIAL_H = ROOT / "gpr" / "cli" / "PotentialOptions.h"
GPNEB_H = ROOT / "gpr" / "neb" / "GPNEB.h"
STENCIL_H = ROOT / "gpr" / "optimization" / "StencilIndex.h"
DEFAULTS_CPP = ROOT / "gpr" / "ParameterDefaults.cpp"
DEFAULTS_H = ROOT / "gpr" / "ParameterDefaults.h"
OVERRIDES = ROOT / "docs" / "cli_overrides.toml"
OUT_GPRN = ROOT / "docs" / "cli_reference.md"
OUT_GPRD = ROOT / "docs" / "cli_reference_gprd.md"

HELPERS = {
    "boolOpt": ("BOOL", "bool"),
    "triOpt": ("BOOL", "bool"),
    "intOpt": ("N", "int"),
    "longOpt": ("N", "int"),
    "u64Opt": ("N", "int"),
    "uintOpt": ("N", "int"),
    "doubleOpt": ("VALUE", "float"),
    "strOpt": ("VALUE", "string"),
    "cstrOpt": ("VALUE", "string"),
    "flagFalse": (None, "flag"),
}

SOURCES = {
    "gpr/cli/PotentialOptions.h": POTENTIAL_H,
}


class Problem(Exception):
    pass


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


_CLEAN: dict[Path, str] = {}


def clean_text(path: Path) -> str:
    """Source text with comments removed and line numbers preserved."""
    if path not in _CLEAN:
        _CLEAN[path] = cx.strip_comments(read(path))
    return _CLEAN[path]


# --------------------------------------------------------------------------
# Literals
# --------------------------------------------------------------------------

NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)")


@dataclass(frozen=True)
class Lit:
    """A resolved default value. kind is bool, num, str, enum, or none."""

    kind: str
    text: str = ""

    @property
    def scalar(self) -> bool:
        return self.kind in ("bool", "num", "str", "enum")


NONE = Lit("none")


class Constants:
    """Resolve the few non-literal initialisers that CliArgs uses."""

    def __init__(self) -> None:
        self._neb = None
        self._canon = None
        self._canon_assign = None

    def neb_member(self, name: str) -> Lit:
        if self._neb is None:
            self._neb = cx.struct_members(clean_text(GPNEB_H), "struct GPNEBConfig {")
        entries = self._neb.get(name)
        if not entries or entries[0]["init"] is None:
            return NONE
        return self.evaluate(entries[0]["init"], entries[0]["type"])

    def canonical(self, name: str) -> Lit:
        if self._canon is None:
            self._canon = cx.struct_members(
                clean_text(DEFAULTS_H), "struct CanonicalDimerDefaultOptions {"
            )
            body = clean_text(DEFAULTS_CPP)
            start = body.index(
                "CanonicalDimerDefaultOptions gprdUnflaggedDimerOptions()"
            )
            end = cx.find_close(body, body.index("{", start))
            self._canon_assign = dict(
                re.findall(r"options\.(\w+)\s*=\s*([^;]+);", body[start:end])
            )
        if name in self._canon_assign:
            return self.evaluate(self._canon_assign[name], "")
        entries = self._canon.get(name)
        if not entries or entries[0]["init"] is None:
            return NONE
        return self.evaluate(entries[0]["init"], entries[0]["type"])

    def stencil_step(self) -> Lit:
        m = re.search(
            r"defaultStencilStep\(\)\s*noexcept\s*\{\s*return\s+([\d.eE+-]+)\s*;",
            clean_text(STENCIL_H),
        )
        return Lit("num", m.group(1)) if m else NONE

    def evaluate(self, expr: str | None, ctype: str) -> Lit:
        if expr is None:
            return NONE
        e = expr.strip()
        if e.startswith("{") and e.endswith("}"):
            e = e[1:-1].strip()
            if not e:
                return NONE
        if e in ("true", "false"):
            return Lit("bool", e)
        if e in ("nullptr", "NULL"):
            return NONE
        m = re.fullmatch(r'"((?:[^"\\]|\\.)*)"', e)
        if m:
            text = cx.decode_literal(m.group(1))
            return Lit("str", text) if text else NONE
        m = re.fullmatch(r"(" + NUMBER.pattern + r")[fFlLuU]*", e)
        if m:
            return Lit("num", m.group(1).lstrip("+"))
        m = re.fullmatch(r"gpr::neb::GPNEBConfig\{\}\.(\w+)", e)
        if m:
            return self.neb_member(m.group(1))
        m = re.fullmatch(r"gpr::gprdUnflaggedDimerOptions\(\)\.(\w+)(\s*!=\s*0)?", e)
        if m:
            lit = self.canonical(m.group(1))
            if m.group(2) and lit.kind == "num":
                return Lit("bool", "true" if float(lit.text) != 0 else "false")
            return lit
        if re.fullmatch(r"gpr::optim::defaultStencilStep\(\)", e):
            return self.stencil_step()
        m = re.fullmatch(r"(?:\w+::)+(\w+)", e)
        if m and not e.endswith(")"):
            return Lit("enum", m.group(1))
        return NONE


def lit_display(lit: Lit) -> str:
    return lit.text


def same_value(lit: Lit, token: str) -> bool:
    """Whether a help-text default token names the same value as ``lit``."""
    t = token.strip().strip("`")
    if lit.kind == "bool":
        words = {
            "true": True,
            "on": True,
            "yes": True,
            "1": True,
            "false": False,
            "off": False,
            "no": False,
            "0": False,
        }
        return t.lower() in words and words[t.lower()] == (lit.text == "true")
    if lit.kind == "num":
        try:
            return float(t) == float(lit.text)
        except ValueError:
            return False
    if lit.kind == "str":
        return t == lit.text
    if lit.kind == "enum":
        return t.lower().replace("-", "_") == lit.text.lower().replace("-", "_")
    return False


HELP_DEFAULT = re.compile(r"\bDefault\s+(?P<tok>[^\s;,:()]+?)[.,;:]?(?=\s|$)")
SIMPLE_SENTENCE = re.compile(
    r"\s*\bDefault\s+(?P<tok>[^\s;,:()]+?)(?P<unit>\s+[A-Za-z][A-Za-z/^0-9-]*)?\.(?=\s|$)"
)


def help_default(desc: str) -> tuple[str, str | None] | None:
    """The first "Default X" in ``desc``: (token, unit) or None."""
    m = HELP_DEFAULT.search(desc)
    if not m:
        return None
    tok = m.group("tok")
    s = SIMPLE_SENTENCE.search(desc)
    unit = (
        s.group("unit").strip()
        if s and s.group("unit") and s.start() <= m.start() + 1
        else None
    )
    return tok, unit


# --------------------------------------------------------------------------
# Option model
# --------------------------------------------------------------------------


@dataclass
class Option:
    flag: str
    short: str | None = None
    argname: str | None = None
    arity: str = "none"  # none | required | optional
    help: str = ""
    members: list[str] = field(default_factory=list)
    reg: str = "Option"
    cond: str | None = None
    where: str = ""
    shared: bool = False


@dataclass
class Row:
    """One documented flag, ready to render."""

    flag: str
    spec: str
    group: str
    type: str
    default: str
    desc: str
    cond: str | None = None
    argument: str = ""
    shared: bool = False
    extra: list[tuple[str, str]] = field(default_factory=list)
    raw: bool = False


def handler_arity(chain: str) -> str:
    m = re.search(r"\.handler\(\s*(?:\[[^\]]*\])\s*(?:\(([^)]*)\))?", chain)
    if not m:
        return "none"
    params = (m.group(1) or "").strip()
    if not params:
        return "none"
    if "optional" in params:
        return "optional"
    return "required"


def chain_members(chain: str, owner: str) -> list[str]:
    names = re.findall(rf"\b{owner}\.(\w+)\s*(?:=(?!=)|\+=)", chain)
    seen: list[str] = []
    for n in names:
        if n not in seen:
            seen.append(n)
    return seen


def parse_options(text: str, base: int, owner: str, helpers: bool) -> list[Option]:
    """Registered options in ``text`` (a function body), in source order.

    ``base`` is the line offset of ``text`` in its file, used for the
    ``where`` label. ``owner`` is the CliArgs variable name (``a`` or
    ``args``). When ``helpers`` is true the gprn registration lambdas are
    recognised as well.
    """
    clean = cx.strip_comments(text)
    conds = cx.conditions_by_line(clean)
    found: list[tuple[int, Option]] = []

    if helpers:
        pat = re.compile(
            r"\b(" + "|".join(HELPERS) + r')\(\s*"(--[\w-]+)"\s*,\s*a\.(\w+)\s*\)'
        )
        for m in pat.finditer(clean):
            kind, flag, member = m.groups()
            arg, _ = HELPERS[kind]
            ln = cx.line_of(clean, m.start())
            found.append(
                (
                    m.start(),
                    Option(
                        flag,
                        None,
                        arg,
                        "none" if arg is None else "required",
                        "",
                        [member],
                        kind,
                        conds[ln],
                        f"{base + ln + 1}",
                    ),
                )
            )

    for m in re.finditer(r'\bOption\(\s*"(--[\w-]+)"(?:\s*,\s*"(-\w)")?\s*\)', clean):
        flag, short = m.groups()
        ln = cx.line_of(clean, m.start())
        add = clean.rfind("parser.add(", 0, m.start())
        chain_end = None
        if add >= 0 and not clean[add + len("parser.add(") : m.start()].strip():
            chain_end = cx.find_close(clean, add + len("parser.add"))
        if chain_end is None:
            chain_end = clean.index(";", m.end())
        chain = clean[m.start() : chain_end]
        an = re.search(r'\.argName\(((?:\s*"(?:[^"\\]|\\.)*")+)\s*\)', chain)
        hp = re.search(r'\.help\(((?:\s*"(?:[^"\\]|\\.)*")+)\s*\)', chain)
        argname = cx.join_literals(an.group(1)) if an else None
        found.append(
            (
                m.start(),
                Option(
                    flag,
                    short,
                    argname,
                    handler_arity(chain)
                    if an or "std::string_view" in chain
                    else "none",
                    cx.join_literals(hp.group(1)) if hp else "",
                    chain_members(chain, owner),
                    "Option",
                    conds[ln],
                    f"{base + ln + 1}",
                ),
            )
        )
    found.sort(key=lambda p: p[0])
    return [o for _, o in found]


def gprn_registrations() -> list[Option]:
    text = clean_text(GPRN_CLI)
    a = text.index("CliArgs parseCli(int argc, char** argv)")
    b = text.index("parser.parse(argc, argv);", a)
    base = text.count("\n", 0, a)
    opts = parse_options(text[a:b], base, "a", helpers=True)
    for o in opts:
        o.where = f"{GPRN_CLI_NAME}:{o.where}"
    return opts


def potential_registrations() -> list[Option]:
    text = clean_text(POTENTIAL_H)
    a = text.index("void addPotentialOptions")
    b = text.index("template <class Args>\npot::RgpotRequest")
    base = text.count("\n", 0, a)
    body = text[a:b]
    clean = cx.strip_comments(body)
    opts: list[Option] = []
    for m in re.finditer(
        r'\b(text|integer)\(\s*"(--[\w-]+)"\s*,\s*((?:\s*"(?:[^"\\]|\\.)*")+)\s*,\s*args\.(\w+)',
        clean,
    ):
        kind, flag, helptext, member = m.groups()
        ln = cx.line_of(clean, m.start())
        opts.append(
            Option(
                flag,
                None,
                "VALUE" if kind == "text" else "N",
                "required",
                cx.join_literals(helptext),
                [member],
                kind,
                None,
                f"gpr/cli/PotentialOptions.h:{base + ln + 1}",
                True,
            )
        )
    for o in parse_options(body, base, "args", helpers=False):
        o.shared = True
        o.where = f"gpr/cli/PotentialOptions.h:{o.where}"
        opts.append(o)
    order = {m.start(): None for m in re.finditer(r'"--[\w-]+"', clean)}
    positions = {}
    for m in re.finditer(r'"(--[\w-]+)"', clean):
        positions.setdefault(m.group(1), m.start())
    opts.sort(key=lambda o: positions.get(o.flag, 0))
    del order
    return opts


def gprd_registrations() -> list[Option]:
    text = clean_text(GPRD_CLI)
    a = text.index("CliArgs parseCli(int argc, char** argv)")
    b = text.index("parser.parse(argc, argv);", a)
    base = text.count("\n", 0, a)
    body = text[a:b]
    clean = cx.strip_comments(body)
    own = parse_options(body, base, "args", helpers=False)
    for o in own:
        o.where = f"{GPRD_CLI_NAME}:{o.where}"
    shared = {o.flag: o for o in potential_registrations()}
    call = clean.index("addPotentialOptions")
    call_line = cx.line_of(clean, call)
    result: list[Option] = []
    inserted = False
    for o in own:
        ln = int(o.where.split(":")[1]) - base - 1
        if not inserted and ln > call_line:
            result.extend(shared.values())
            inserted = True
        result.append(o)
    if not inserted:
        result.extend(shared.values())
    return result


# --------------------------------------------------------------------------
# kFlagDocs
# --------------------------------------------------------------------------


@dataclass
class FlagDoc:
    group: str
    spec: str
    desc: str
    cond: str | None
    line: int

    @property
    def flag(self) -> str:
        return self.spec.split()[0]

    @property
    def placeholder(self) -> str:
        parts = self.spec.split(None, 1)
        return parts[1] if len(parts) > 1 else ""


def parse_flag_docs() -> list[FlagDoc]:
    text = clean_text(GPRN_FLAGDOCS)
    start = text.index("constexpr FlagDoc kFlagDocs[] = {")
    open_idx = text.index("{", start)
    close_idx = cx.find_close(text, open_idx)
    body = text[open_idx + 1 : close_idx]
    base = text.count("\n", 0, open_idx + 1)
    clean = cx.strip_comments(body)
    conds = cx.conditions_by_line(clean)
    rows: list[FlagDoc] = []
    i, n = 0, len(clean)
    while i < n:
        c = clean[i]
        if c == "#":
            i = clean.find("\n", i)
            if i < 0:
                break
            continue
        if c == "{":
            j = cx.find_close(clean, i)
            entry = clean[i + 1 : j]
            parts = cx.split_top_level(entry)
            if len(parts) != 3:
                raise Problem(
                    f"kFlagDocs entry near line {base + cx.line_of(clean, i) + 1} has {len(parts)} fields"
                )
            ln = cx.line_of(clean, i)
            rows.append(
                FlagDoc(
                    cx.join_literals(parts[0]),
                    cx.join_literals(parts[1]),
                    cx.join_literals(parts[2]),
                    conds[ln],
                    base + ln + 1,
                )
            )
            i = j + 1
            continue
        i += 1
    return rows


def parse_help_epilogue() -> str:
    """The text of the ``--help, -h`` row printed after the groups."""
    text = read(GPRN_CLI)
    m = re.search(r'"\s*Show this help message and exit\.\\n"', text)
    if not m:
        raise Problem(
            f"{GPRN_CLI_NAME}: the '--help, -h' row of printGroupedHelp changed"
        )
    return "Show this help message and exit."


# --------------------------------------------------------------------------
# Overrides
# --------------------------------------------------------------------------


def load_overrides() -> dict:
    with open(OVERRIDES, "rb") as fh:
        return tomllib.load(fh)


def verify_strings(ov: dict) -> list[str]:
    errors = []
    cache: dict[str, str] = {}

    def check(where: str, spec: str, present: bool = True) -> None:
        if "::" not in spec:
            errors.append(f"{where}: verify entry {spec!r} needs 'file::text'")
            return
        name, needle = spec.split("::", 1)
        path = SOURCES.get(name) or (ROOT / name)
        if not path.exists():
            errors.append(f"{where}: verify file {name} does not exist")
            return
        if name not in cache:
            cache[name] = read(path)
        if present and needle not in cache[name]:
            errors.append(f"{where}: {name} no longer contains {needle!r}")
        if not present and needle in cache[name]:
            errors.append(
                f"{where}: {name} now contains {needle!r}, so the note that depends on its absence is stale"
            )

    def walk(prefix: str, node) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "verify":
                    for s in v:
                        check(prefix, s)
                elif k == "absent":
                    for s in v:
                        check(prefix, s, present=False)
                else:
                    walk(f"{prefix}.{k}" if prefix else k, v)
        elif isinstance(node, list):
            for i, item in enumerate(node):
                walk(f"{prefix}[{i}]", item)

    walk("", ov)
    return errors


# --------------------------------------------------------------------------
# Row construction
# --------------------------------------------------------------------------

PATH_WORDS = re.compile(
    r"(?i)\b(file|path|dir|directory|report)\b|\.(con|h5|toml|json|pt2?|bin|xyz|cif|yaml)\b"
)
LOWER_WORD = re.compile(r"[a-z][a-z0-9_:-]*")


def member_ctype(cliargs: dict, member: str) -> str:
    entries = cliargs.get(member)
    return (
        entries[0]["type"].replace("const", "").replace("&", "").strip()
        if entries
        else ""
    )


def member_type(ctype: str) -> str:
    if ctype == "bool":
        return "bool"
    if ctype in (
        "int",
        "long",
        "unsigned int",
        "uint64_t",
        "unsigned",
        "std::size_t",
        "size_t",
    ):
        return "int"
    if ctype in ("double", "float"):
        return "float"
    return "string"


def decide_type(reg: Option, placeholder: str, cliargs: dict) -> str:
    if reg.arity == "none":
        return "flag"
    inner = placeholder.strip().strip("<>")
    if reg.argname in ("BOOL", "[BOOL]"):
        return "bool"
    if reg.reg in HELPERS:
        base = HELPERS[reg.reg][1]
    elif reg.reg == "text":
        base = "string"
    elif reg.reg == "integer":
        base = "int"
    else:
        base = (
            member_type(member_ctype(cliargs, reg.members[0]))
            if reg.members
            else "string"
        )
    alts = inner.split("|")
    if len(alts) > 1 and all(LOWER_WORD.fullmatch(a) for a in alts):
        return "choice"
    if base == "string" and PATH_WORDS.search(inner):
        return "path"
    return base


def literal_default(reg: Option, cliargs: dict, consts: Constants) -> Lit:
    if not reg.members:
        return NONE
    member = reg.members[0]
    entries = cliargs.get(member)
    if not entries:
        return NONE
    lit = consts.evaluate(entries[0]["init"], entries[0]["type"])
    ctype = member_ctype(cliargs, member)
    if (
        lit.kind == "num"
        and ctype == "int"
        and reg.arity != "none"
        and (reg.reg == "triOpt" or reg.argname in ("BOOL", "[BOOL]"))
    ):
        return {
            "-1": Lit("unset"),
            "0": Lit("bool", "false"),
            "1": Lit("bool", "true"),
        }.get(lit.text, lit)
    return lit


def fmt_default(token: str, unit: str | None = None) -> str:
    return f"`{token}`" + (f" {unit}" if unit else "")


def resolve_default(flag, typ, lit, desc, problems, override, strict=True):
    """Return (default text, description with a bare 'Default X.' sentence removed)."""
    hd = help_default(desc) if strict else lenient_default(desc)
    stripped = strip_default_sentence(desc) if strict else desc
    if "default" in override:
        if not override.get("reason"):
            problems.append(f"{flag}: an override of 'default' needs a 'reason'")
        return override["default"], stripped
    if typ == "flag":
        return (fmt_default(*hd) if hd else "off"), stripped
    if lit.kind == "unset":
        return "unset", stripped
    if lit.scalar:
        if hd and not same_value(lit, hd[0]):
            problems.append(
                f"{flag}: the CliArgs initialiser is {lit.text!r} but the help text says "
                f"'Default {hd[0]}'. Fix the help text, or record the reason with "
                f"default = ... and reason = ... in {OVERRIDES.relative_to(ROOT)}"
            )
        shown = hd[0] if lit.kind == "enum" and hd else lit.text
        return fmt_default(shown, hd[1] if hd and hd[0] == shown else None), stripped
    if hd:
        return fmt_default(*hd), stripped
    return "unset", desc


def lenient_default(desc: str):
    for m in re.finditer(r"\bdefault[ =]+(?P<tok>[^\s;,:()]+)", desc, re.I):
        tok = m.group("tok").rstrip(".")
        if re.fullmatch(NUMBER.pattern, tok) or tok.lower() in (
            "true",
            "false",
            "on",
            "off",
        ):
            return tok, None
    return None


def strip_default_sentence(desc: str) -> str:
    m = SIMPLE_SENTENCE.search(desc)
    if not m:
        return desc
    return (desc[: m.start()] + desc[m.end() :]).strip()


def macro_note(cond: str | None, ov: dict, problems: list[str], flag: str) -> str:
    if not cond:
        return ""
    names = []
    for part in cond.split(" && "):
        neg = part.startswith("!")
        macro = part.lstrip("!")
        option = ov.get("macros", {}).get(macro)
        if option is None:
            problems.append(
                f"{flag}: conditional on {macro}, which has no entry in [macros] of {OVERRIDES.name}"
            )
            continue
        names.append(f"`{option}` disabled" if neg else f"`{option}` enabled")
    return "Present only when built with " + " and ".join(names) + "." if names else ""


def build_gprn(ov: dict, problems: list[str]) -> tuple[list[Row], dict]:
    docs = parse_flag_docs()
    regs = gprn_registrations()
    pot = potential_registrations()
    reg_by_flag: dict[str, Option] = {}
    for o in regs + pot:
        if o.flag in reg_by_flag:
            problems.append(f"{o.where}: {o.flag} is registered twice")
        reg_by_flag[o.flag] = o
    cliargs = cx.struct_members(clean_text(GPRN_H), "struct CliArgs {")
    consts = Constants()
    flag_ov = ov.get("gprn", {}).get("flag", {})

    by_flag: dict[str, list[FlagDoc]] = {}
    for d in docs:
        by_flag.setdefault(d.flag, []).append(d)
    for flag, rows_ in by_flag.items():
        if flag not in reg_by_flag:
            problems.append(
                f"{GPRN_FLAGDOCS_NAME}:{rows_[0].line}: kFlagDocs documents {flag}, which parseCli does not register"
            )
        for extra in rows_[1:]:
            if not extra.spec.startswith(flag + " "):
                problems.append(
                    f"{GPRN_FLAGDOCS_NAME}:{extra.line}: duplicate kFlagDocs row for {flag}"
                )
    for flag, o in reg_by_flag.items():
        if flag != "--help" and flag not in by_flag:
            problems.append(f"{o.where}: {flag} is registered but has no kFlagDocs row")
    for flag in flag_ov:
        if flag not in reg_by_flag:
            problems.append(
                f'{OVERRIDES.name}: [gprn.flag."{flag}"] names a flag that no longer exists'
            )

    rows: list[Row] = []
    for flag, group_docs in by_flag.items():
        reg = reg_by_flag.get(flag)
        if reg is None:
            continue
        d = group_docs[0]
        override = flag_ov.get(flag, {})
        if "members" in override:
            reg = Option(**{**reg.__dict__, "members": override["members"]})
        typ = override.get("type") or decide_type(
            reg, d.placeholder or (reg.argname or ""), cliargs
        )
        lit = literal_default(reg, cliargs, consts)
        default, text = resolve_default(flag, typ, lit, d.desc, problems, override)
        raw = "description" in override
        if raw:
            text = override["description"]
        elif text and (text[-1].isalnum() or text[-1] in ")]"):
            text += "."
        extras = [(x.spec, x.desc) for x in group_docs[1:]]
        row = Row(
            flag,
            d.spec,
            d.group,
            typ,
            default,
            text,
            d.cond,
            "",
            reg.shared,
            extras,
            raw,
        )
        rows.append(row)
    rows.append(
        Row(
            "--help",
            "--help, -h",
            "Diagnostics",
            "flag",
            "n/a",
            parse_help_epilogue(),
            None,
        )
    )
    return rows, {"cliargs": cliargs, "regs": reg_by_flag, "docs": docs}


# --------------------------------------------------------------------------
# gprd
# --------------------------------------------------------------------------

GENERIC_WORDS = {"or", "bare", "true", "false", "default"}


def strip_syntax(h: str) -> str:
    h = re.sub(r"\{[^}]*\}|\[[^\]]*\]|<[^>]*>", " ", h)
    h = re.sub(r"\((?:bare|default)[^)]*\)", " ", h)
    h = re.sub(r"\S+(?:\|\S+)+", " ", h)
    return h


def is_vacuous(flag: str, help_text: str) -> bool:
    h = help_text.strip().lower()
    if not h:
        return True
    stem = flag[2:].lower()
    if h.startswith(stem):
        h = h[len(stem) :]
    flag_words = set(re.split(r"[-_]", stem))
    words = [
        w
        for w in re.findall(r"[a-z][a-z0-9_]+", strip_syntax(h))
        if w not in flag_words and w not in GENERIC_WORDS
    ]
    return not words


def tidy_sentence(text: str) -> str:
    text = " ".join(text.split())
    if not text:
        return text
    first = text.split()[0]
    if re.fullmatch(r"[a-z]+(?:-[a-z]+)*", first):
        text = text[0].upper() + text[1:]
    if text[-1].isalnum() or text[-1] in ")]":
        text += "."
    return text


def clean_help(flag: str, text: str) -> str:
    """Drop a leading copy of the flag name and the argument-syntax asides from a gprd help string."""
    t = " ".join(text.split()).rstrip(".")
    stem = flag[2:]
    if t.lower().startswith(stem.lower()) and (
        len(t) == len(stem) or t[len(stem)] in " ;:,("
    ):
        t = t[len(stem) :]
    t = re.sub(r"\[(?:true\|false|BOOL)\]", "", t)
    t = re.sub(r"\((?:bare=true|bare)(?:,\s*default[ =]\w+)?\)", "", t)
    t = re.sub(r"\(default[= ]\w+\)", "", t)
    t = re.sub(r"[;,]?\s*bare or\s*", "", t)
    t = re.sub(r"[;,]\s*default (?:on|off)\b", "", t)
    t = re.sub(r"\s+([;,.])", r"\1", t)
    t = re.sub(r"^[;:,\s]+|[;,\s]+$", "", t)
    t = re.sub(r"\s{2,}", " ", t)
    if not t:
        return text
    t = tidy_sentence(t)
    return t if t[-1] in ".!?" else t + "."


def build_gprd(ov: dict, problems: list[str], gprn_rows: list[Row]) -> list[Row]:
    regs = gprd_registrations()
    cliargs = cx.struct_members(clean_text(GPRD_H), "struct CliArgs {")
    consts = Constants()
    flag_ov = ov.get("gprd", {}).get("flag", {})
    gprn_by_flag = {r.flag: r for r in gprn_rows}
    gprn_cliargs = cx.struct_members(clean_text(GPRN_H), "struct CliArgs {")
    gprn_regs = {o.flag: o for o in gprn_registrations() + potential_registrations()}
    names = [o.flag for o in regs]
    for flag in flag_ov:
        if flag not in names:
            problems.append(
                f'{OVERRIDES.name}: [gprd.flag."{flag}"] names an option that no longer exists'
            )
    for flag in {f for f in names if names.count(f) > 1}:
        problems.append(f"{GPRD_CLI_NAME}: {flag} is registered twice")

    rows: list[Row] = []
    for o in regs:
        override = flag_ov.get(o.flag, {})
        reg = Option(**{**o.__dict__, "members": override.get("members", o.members)})
        arg = o.argname or ""
        typ = override.get("type") or decide_type(reg, arg, cliargs)
        lit = literal_default(reg, cliargs, consts)
        help_text = o.help
        source = "gprd"
        twin = None
        if "description" in override:
            text, source = override["description"], "override"
        elif is_vacuous(o.flag, help_text):
            twin = gprn_by_flag.get(o.flag)
            twin_reg = gprn_regs.get(o.flag)
            same = (
                twin is not None
                and twin_reg is not None
                and reg.members
                and twin_reg.members
                and reg.members[0] == twin_reg.members[0]
                and member_type(member_ctype(cliargs, reg.members[0]))
                == member_type(member_ctype(gprn_cliargs, twin_reg.members[0]))
            )
            if same:
                twin_lit = literal_default(twin_reg, gprn_cliargs, consts)
                if (
                    lit.scalar
                    and twin_lit.scalar
                    and not same_value(twin_lit, lit.text)
                ):
                    problems.append(
                        f"{o.flag}: gprd default {lit.text!r} differs from the gprn default {twin_lit.text!r}, "
                        f"so the gprn description cannot be reused; add description = ... to "
                        f'[gprd.flag."{o.flag}"] in {OVERRIDES.relative_to(ROOT)}'
                    )
                text, source = twin.desc, "gprn"
            else:
                problems.append(
                    f"{o.where}: the help text of {o.flag} is {help_text!r}, which does not describe the option. "
                    f'Write a help string in {GPRD_CLI_NAME}, or add description = ... to [gprd.flag."{o.flag}"] in '
                    f"{OVERRIDES.relative_to(ROOT)}"
                )
                text = help_text
        else:
            text = tidy_sentence(help_text)
        default, text = resolve_default(
            o.flag, typ, lit, text, problems, override, strict=False
        )
        if source == "gprd":
            text = clean_help(o.flag, text)
        if (
            source == "gprn"
            and not lit.scalar
            and lit.kind != "unset"
            and "default" not in override
        ):
            default = twin.default
        spec = o.flag + (f" {arg}" if arg else "")
        row = Row(
            o.flag,
            spec,
            "",
            typ,
            default,
            text,
            o.cond,
            arg,
            o.shared,
            [],
            source == "override",
        )
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------

INLINE_CODE = re.compile(
    r"--[a-z0-9][a-z0-9-]*[a-z0-9]"
    r"|(?:[A-Za-z0-9_]+:)?<[A-Za-z0-9_.|:= /-]+>"
    r"|\$[A-Z_][A-Z0-9_]*"
    r"|-D[a-z_0-9]+=[a-z0-9]+"
    r"|\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+=\w+"
    r"|\b\w+(?:::\w+)+"
)


def inline(text: str) -> str:
    """Mark flags, placeholders, variables and scoped names in plain help text as code."""
    out = []
    for part in re.split(r"(`[^`]*`)", text):
        if part.startswith("`") and part.endswith("`") and len(part) > 1:
            out.append(part)
            continue
        marked = INLINE_CODE.sub(lambda m: f"`{m.group(0)}`", part)
        pieces = re.split(r"(`[^`]*`)", marked)
        out.append(
            "".join(
                p if p.startswith("`") and len(p) > 1 else p.replace("*", "\\*")
                for p in pieces
            )
        )
    return "".join(out)


def cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def normalise_spec(spec: str) -> str:
    """Show every argument placeholder in angle brackets, one style on both pages."""
    parts = spec.split(None, 1)
    if len(parts) < 2 or parts[1].startswith("-"):
        return spec
    ph = parts[1]
    if ph.startswith("[") and ph.endswith("]"):
        return f"{parts[0]} [<{ph[1:-1]}>]"
    if ph.startswith("<") and ph.endswith(">"):
        return spec
    return f"{parts[0]} <{ph}>"


def spec_cell(spec: str) -> str:
    return "`" + normalise_spec(spec).replace("|", "\\|") + "`"


def description(row: Row, ov: dict, problems: list[str]) -> str:
    text = row.desc if row.raw else inline(row.desc)
    for spec, extra in row.extra:
        text += f" For `{spec}`: {inline(extra)}"
    note = macro_note(row.cond, ov, problems, row.flag)
    flag_note = ov.get("_flag_notes", {}).get(row.flag, "")
    for part in (flag_note, note):
        if part:
            text += " " + part
    return cell(text)


def render_table(rows: list[Row], ov: dict, problems: list[str], head: str) -> str:
    lines = [f"| {head} | Type | Default | Description |", "| --- | --- | --- | --- |"]
    for r in rows:
        lines.append(
            f"| {spec_cell(r.spec)} | {r.type} | {cell(r.default)} | {description(r, ov, problems)} |"
        )
    return "\n".join(lines)


def flag_notes(ov: dict, which: str) -> dict:
    notes = {}
    for flag, entry in ov.get(which, {}).get("flag", {}).items():
        if "note" in entry:
            notes[flag] = entry["note"].strip()
    return notes


def render_page(which: str, rows: list[Row], ov: dict, problems: list[str]) -> str:
    cfg = ov.get(which, {})
    ov = {**ov, "_flag_notes": flag_notes(ov, which)}
    out = [
        "<!-- Generated by scripts/gen_cli_reference.py from the sources; do not edit. -->",
        "",
    ]
    out.append(f"# {cfg['title']}")
    out.append("")
    out.append(cfg["generated_note"].strip())
    out.append("")
    no_value = ", ".join(f"`{r.flag}`" for r in rows if r.type == "flag")
    preamble = (
        cfg["preamble"]
        .replace("@@FLAG_COUNT@@", str(len(rows)))
        .replace("@@NO_VALUE_FLAGS@@", no_value)
    )
    out.append(preamble.strip())
    out.append("")
    groups: list[str] = []
    for r in rows:
        if r.group not in groups:
            groups.append(r.group)
    if which == "gprd":
        groups = [g["name"] for g in cfg["group"]]
    sections = cfg.get("section", [])
    for s in sections:
        if s["after"] not in groups and s["after"] != "end":
            problems.append(
                f"{OVERRIDES.name}: [[{which}.section]] after {s['after']!r}, which is not a group"
            )

    def emit_sections(after: str) -> None:
        for s in sections:
            if s["after"] == after:
                out.append("#" * s.get("level", 2) + " " + s["title"])
                out.append("")
                out.append(s["body"].strip())
                out.append("")

    group_cfg = (
        {g["name"]: g for g in cfg.get("group", [])}
        if which == "gprd"
        else cfg.get("group", {})
    )
    for name in groups:
        out.append(f"## {name}")
        out.append("")
        intro = group_cfg.get(name, {}).get("intro")
        if intro:
            out.append(intro.strip())
            out.append("")
        members = [r for r in rows if r.group == name]
        out.append(
            render_table(members, ov, problems, "Option" if which == "gprd" else "Flag")
        )
        out.append("")
        emit_sections(name)
    emit_sections("end")
    return "\n".join(out).rstrip() + "\n"


def assign_gprd_groups(ov: dict, rows: list[Row], problems: list[str]) -> list[Row]:
    cfg = ov.get("gprd", {})
    where: dict[str, str] = {}
    for g in cfg.get("group", []):
        for flag in g.get("flags", []):
            if flag in where:
                problems.append(
                    f"{OVERRIDES.name}: {flag} is in groups {where[flag]!r} and {g['name']!r}"
                )
            where[flag] = g["name"]
    present = {r.flag for r in rows}
    for flag in where:
        if flag not in present:
            problems.append(
                f"{OVERRIDES.name}: gprd group {where[flag]!r} lists {flag}, which does not exist"
            )
    ordered: list[Row] = []
    for g in cfg.get("group", []):
        by_flag = {r.flag: r for r in rows}
        for flag in g.get("flags", []):
            if flag in by_flag:
                by_flag[flag].group = g["name"]
                ordered.append(by_flag[flag])
    for r in rows:
        if r.flag not in where:
            problems.append(
                f"{OVERRIDES.name}: gprd option {r.flag} is in no group; add it to a [[gprd.group]] flags list"
            )
    return ordered


# --------------------------------------------------------------------------
# Checks against a built tree
# --------------------------------------------------------------------------

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def run_help(exe: Path, *args: str) -> str | None:
    env = dict(os.environ, NO_COLOR="1", COLUMNS="100000", TERM="dumb")
    try:
        r = subprocess.run(
            [str(exe), *args],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return ANSI.sub("", r.stdout + (r.stderr if not r.stdout else ""))


def check_gprn_binary(
    exe: Path, docs: list[FlagDoc], ov: dict, rows: list[Row], info: dict
) -> list[str]:
    problems = []
    out = run_help(exe, "--help")
    if out is None:
        return [f"{exe}: could not run --help"]
    seen: dict[str, str] = {}
    for line in out.splitlines():
        m = re.match(r"^  (--\S(?:.*?\S)?)(?: {2,})(.*)$", line)
        if m:
            seen.setdefault(m.group(1), m.group(2))
    expected = {d.spec: d for d in docs}
    for spec, d in expected.items():
        if spec not in seen:
            if d.cond:
                continue
            problems.append(
                f"{exe}: --help has no row {spec!r} ({GPRN_FLAGDOCS_NAME}:{d.line})"
            )
        elif seen[spec].strip() != d.desc.strip():
            problems.append(f"{exe}: --help text of {spec!r} differs from kFlagDocs")
    for spec in seen:
        if spec not in expected and spec != "--help, -h":
            problems.append(
                f"{exe}: --help prints {spec!r}, which kFlagDocs does not contain"
            )
    dump = run_help(exe, "--dump-cli-args")
    if dump:
        values = dict(line.split("=", 1) for line in dump.splitlines() if "=" in line)
        problems += compare_dump(values, rows, info, ov)
    return problems


def dump_key_for_member() -> dict[str, tuple[str, str]]:
    text = clean_text(GPRN_CLI)
    start = text.index("void dumpCliArgs")
    end = cx.find_close(text, text.index("{", start))
    body = text[start:end]
    mapping: dict[str, tuple[str, str]] = {}
    for m in re.finditer(r'\badd\(\s*"(\w+)"\s*,', body):
        close = cx.find_close(body, body.index("(", m.start()))
        expr = " ".join(body[m.end() : close].split())
        simple = re.fullmatch(
            r"(bstr|dstr|cstr|std::to_string|std::string)?\(?a\.(\w+)\)?", expr
        )
        if simple:
            mapping[simple.group(2)] = (m.group(1), simple.group(1) or "")
    return mapping


def compare_dump(values: dict, rows: list[Row], info: dict, ov: dict) -> list[str]:
    problems = []
    mapping = dump_key_for_member()
    flag_ov = ov.get("gprn", {}).get("flag", {})
    consts = Constants()
    for row in rows:
        reg = info["regs"].get(row.flag)
        if reg is None or not reg.members or "default" in flag_ov.get(row.flag, {}):
            continue
        member = reg.members[0]
        if member not in mapping or row.type == "flag":
            continue
        key, _ = mapping[member]
        if key not in values:
            continue
        lit = literal_default(reg, info["cliargs"], consts)
        if not lit.scalar:
            continue
        actual = values[key].strip()
        ok = True
        if lit.kind == "num":
            try:
                a, b = float(actual), float(lit.text)
                ok = abs(a - b) <= 1e-6 + 1e-6 * abs(b)
            except ValueError:
                ok = False
        elif lit.kind == "bool":
            ok = actual == lit.text
        elif lit.kind == "enum":
            ok = actual.lower().replace("-", "_") == lit.text.lower().replace("-", "_")
        else:
            ok = actual == lit.text
        if not ok:
            problems.append(
                f"gprn --dump-cli-args: {row.flag} (key {key}) is {actual!r} but the source initialiser gives {lit.text!r}"
            )
    return problems


def check_gprd_binary(exe: Path, regs: list[Option]) -> list[str]:
    out = run_help(exe, "--help")
    if out is None:
        return [f"{exe}: could not run --help"]
    seen: dict[str, str] = {}
    in_options = False
    for line in out.splitlines():
        if line.startswith("options:"):
            in_options = True
            continue
        m = re.match(r"^  (--[\w-]+)(?: (\S+))?(?: {2,}.*)?$", line)
        if in_options and m:
            seen[m.group(1)] = m.group(2) or ""
    problems = []
    for o in regs:
        if o.flag not in seen:
            if o.cond:
                continue
            problems.append(f"{exe}: --help has no option {o.flag} ({o.where})")
        else:
            shown = seen[o.flag]
            expected = f"[{o.argname}]" if o.arity == "optional" else o.argname
            if expected and shown != expected:
                problems.append(
                    f"{exe}: {o.flag} shows argument {shown!r}, source registers {expected!r}"
                )
            if not o.argname and shown:
                problems.append(
                    f"{exe}: {o.flag} shows argument {shown!r}, source registers none"
                )
    known = {o.flag for o in regs}
    for flag in seen:
        if flag not in known:
            problems.append(
                f"{exe}: --help lists {flag}, which {GPRD_CLI_NAME} does not register"
            )
    return problems


def find_build_dir(arg: str | None) -> Path | None:
    candidates = [Path(arg)] if arg else [ROOT / "builddir", ROOT / "build"]
    for c in candidates:
        if (c / "gprn").is_file() or (c / "gprd").is_file():
            return c
    return None


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def generate(build_dir: Path | None) -> tuple[dict[Path, str], list[str], str]:
    problems: list[str] = []
    ov = load_overrides()
    problems += verify_strings(ov)
    gprn_rows, info = build_gprn(ov, problems)
    gprd_rows = build_gprd(ov, problems, gprn_rows)
    gprd_regs = gprd_registrations()
    gprd_rows = assign_gprd_groups(ov, gprd_rows, problems)
    pages = {
        OUT_GPRN: render_page("gprn", gprn_rows, ov, problems),
        OUT_GPRD: render_page("gprd", gprd_rows, ov, problems),
    }
    note = "build tree: none found, binary cross-checks skipped"
    if build_dir is not None:
        parts = []
        stale = []
        for name, sources, check in (
            (
                "gprn",
                (ROOT / "main_neb.cpp", *sorted(GPRN_DIR.iterdir()), POTENTIAL_H),
                lambda exe: check_gprn_binary(exe, info["docs"], ov, gprn_rows, info),
            ),
            (
                "gprd",
                (ROOT / "main.cpp", *sorted(GPRD_DIR.iterdir()), POTENTIAL_H),
                lambda exe: check_gprd_binary(exe, gprd_regs),
            ),
        ):
            exe = build_dir / name
            if not exe.is_file():
                continue
            if exe.stat().st_mtime < max(src.stat().st_mtime for src in sources):
                stale.append(name)
                continue
            problems += check(exe)
            parts.append(name)
        where = (
            build_dir.relative_to(ROOT) if build_dir.is_relative_to(ROOT) else build_dir
        )
        note = f"build tree {where}: {' and '.join(parts) or 'no binary'} --help cross-checked"
        if stale:
            note += f"; {' and '.join(stale)} older than the sources, rebuild to cross-check"
    return pages, problems, note


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--write", action="store_true", help="regenerate the committed pages"
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="exit 1 when a committed page is stale or a source check fails",
    )
    ap.add_argument(
        "--build-dir",
        help="build tree whose gprn and gprd are cross-checked (default: builddir if present)",
    )
    args = ap.parse_args(argv)

    try:
        pages, problems, note = generate(find_build_dir(args.build_dir))
    except Problem as error:
        print(f"gen_cli_reference: {error}", file=sys.stderr)
        return 1
    if problems:
        print(
            "gen_cli_reference: the sources and the overrides disagree:",
            file=sys.stderr,
        )
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 1
    if args.write:
        for path, text in pages.items():
            path.write_text(text, encoding="utf-8")
            print(f"wrote {path.relative_to(ROOT)}")
        print(note)
        return 0
    stale = []
    for path, text in pages.items():
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if current != text:
            stale.append(path)
            diff = difflib.unified_diff(
                current.splitlines(),
                text.splitlines(),
                f"committed {path.name}",
                f"generated {path.name}",
                lineterm="",
                n=0,
            )
            shown = list(diff)
            print("\n".join(shown[:40]), file=sys.stderr)
            if len(shown) > 40:
                print(f"... {len(shown) - 40} more diff lines", file=sys.stderr)
    if stale:
        names = ", ".join(str(p.relative_to(ROOT)) for p in stale)
        print(
            f"gen_cli_reference: {names} out of date. Run: python scripts/gen_cli_reference.py --write",
            file=sys.stderr,
        )
        return 1
    print(f"CLI reference up to date ({len(pages)} pages; {note})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
