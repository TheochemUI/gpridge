#!/usr/bin/env python3
"""Generate the Fortran API reference page from fortran/gpr_optim.f90.

Every public entity of the gpr_optim module is listed: named constants,
derived types with their components and type-bound procedures, abstract
callback interfaces, and module procedures with their dummy-argument
declarations. Text comes from the comment lines directly above each
declaration.

    python scripts/gen_fortran_reference.py --write  # rewrite the page
    python scripts/gen_fortran_reference.py --check  # exit 1 if stale

A comment banner (a title between two lines of = or - characters) ends the
comment block above it, so a banner title never joins the comment of the
declaration that follows; it names the first constant group after it.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "fortran" / "gpr_optim.f90"
PAGE = ROOT / "docs" / "orgmode" / "reference" / "fortran_api.org"

# The listings are declarations, not programs, so the example runner must not compile them.
SRC_BLOCK = "#+begin_src fortran :eval no :why declaration-listing"


def logical_lines(text: str) -> list[tuple[str, str]]:
    """(code, comment-block-above) per statement, continuations joined.

    A banner is a title between two rule lines of = or - characters. It ends
    the comment block above it and names only the statement that follows it
    directly, when that statement has no comment of its own.
    """
    out: list[tuple[str, str]] = []
    comments: list[str] = []
    banner: str = ""
    in_banner = False
    pending = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if stripped.startswith("!"):
            body = stripped.lstrip("!").lstrip(">").strip()
            if body and set(body) <= set("=-"):
                if in_banner:
                    banner = " ".join(comments)
                    in_banner = False
                else:
                    in_banner = True
                    banner = ""
                comments = []
            elif body:
                comments.append(body)
            continue
        code = re.sub(r"\s*!.*$", "", raw) if "'" not in raw else raw
        if not stripped:
            comments = []
            banner = ""
            continue
        if pending:
            code = pending + " " + code.strip().lstrip("&").strip()
        if code.rstrip().endswith("&"):
            pending = code.rstrip()[:-1].rstrip()
            continue
        pending = ""
        out.append((code.strip(), " ".join(comments) or banner))
        comments = []
        banner = ""
    return out


def public_names(lines) -> list[str]:
    names: list[str] = []
    for code, _ in lines:
        m = re.match(r"public\s*::\s*(.+)", code, re.I)
        if m:
            names += [n.strip() for n in m.group(1).split(",")]
    return names


def org(text: str) -> str:
    return text.replace("|", "/")


def constants(lines):
    groups: list[tuple[str, list[tuple[str, str]]]] = []
    current = None
    for code_, comment in lines:
        m = re.match(
            r"integer\(c_int\),\s*parameter,\s*public\s*::\s*(\w+)\s*=\s*(-?\d+)",
            code_,
        )
        if not m:
            continue
        if comment or current is None:
            current = (comment or "Constants", [])
            groups.append(current)
        current[1].append((m.group(1), m.group(2)))
    return groups


def derived_types(lines, public):
    types = []
    i = 0
    while i < len(lines):
        code_, comment = lines[i]
        m = re.match(r"type\s*,\s*([^:]*?)::\s*(\w+)", code_, re.I)
        if m and ("public" in m.group(1).lower() or m.group(2) in public):
            name, attrs = m.group(2), m.group(1)
            comps, bindings, private = [], [], False
            i += 1
            in_contains = False
            while not re.match(r"end\s+type", lines[i][0], re.I):
                c, note = lines[i]
                if c.lower() == "private":
                    private = True
                elif c.lower() == "contains":
                    in_contains = True
                elif in_contains:
                    b = re.match(
                        r"procedure\s*(,[^:]*)?::\s*(\w+)\s*=>\s*(\w+)", c, re.I
                    )
                    if b and "private" not in (b.group(1) or "").lower():
                        bindings.append((b.group(2), b.group(3)))
                elif "::" in c and not private:
                    comps.append((c, note))
                i += 1
            types.append((name, attrs, comment, comps, bindings))
        i += 1
    return types


def procedures(lines):
    """name -> (kind, args, result, declarations, comment)."""
    procs = {}
    i = 0
    while i < len(lines):
        code_, comment = lines[i]
        m = re.match(
            r"(?:(?:pure|elemental|recursive|impure)\s+)*"
            r"(?:(?:[\w()=,*\s]+?)\s+)?(subroutine|function)\s+(\w+)\s*\(([^)]*)\)"
            r"(?:\s*result\s*\((\w+)\))?",
            code_,
            re.I,
        )
        if m and not code_.lower().startswith("end"):
            kind, name = m.group(1).lower(), m.group(2)
            args = [a.strip() for a in m.group(3).split(",") if a.strip()]
            result = m.group(4) or (name if kind == "function" else None)
            wanted = {a.lower() for a in args} | ({result.lower()} if result else set())
            decls = []
            prefix = code_[: m.start(1)].strip()
            j = i + 1
            while j < len(lines) and not re.match(
                r"end\s+(subroutine|function)", lines[j][0], re.I
            ):
                c = lines[j][0]
                if "::" in c and not c.lower().startswith(("import", "use")):
                    declared = c.split("::", 1)[1]
                    names = {
                        re.match(r"\s*(\w+)", d).group(1).lower()
                        for d in re.split(r",(?![^(]*\))", declared)
                        if re.match(r"\s*\w", d)
                    }
                    if names & wanted:
                        decls.append(c)
                elif c.lower().startswith("procedure(") and "::" in c:
                    decls.append(c)
                j += 1
            procs.setdefault(name, (kind, args, result, decls, comment, prefix))
            i = j
        i += 1
    return procs


def signature(name, proc) -> list[str]:
    kind, args, result, decls, _, prefix = proc
    head = f"{kind} {name}({', '.join(args)})"
    if prefix:
        head = f"{prefix} {head}"
    if kind == "function" and result and result != name:
        head += f" result({result})"
    return [head] + ["  " + d for d in decls]


def interface_blocks(text: str, names: list[str]):
    out = []
    for name in names:
        m = re.search(
            rf"^\s*(subroutine|function)\s+{name}\b.*?^\s*end\s+\1",
            text,
            re.S | re.M | re.I,
        )
        if m:
            body = [
                line.rstrip()
                for line in m.group(0).splitlines()
                if not line.strip().lower().startswith("import")
            ]
            indent = min(
                len(line) - len(line.lstrip()) for line in body if line.strip()
            )
            out.append((name, "\n".join(line[indent:] for line in body)))
    return out


def render(text: str) -> str:
    lines = logical_lines(text)
    public = public_names(lines)
    procs = procedures(lines)
    out = [
        "#+TITLE: Fortran API",
        "#+OPTIONS: toc:nil todo:nil num:nil author:nil",
        "",
        "# This page is generated by scripts/gen_fortran_reference.py from",
        "# fortran/gpr_optim.f90. Edit the module and run:",
        "# python scripts/gen_fortran_reference.py --write",
        "",
        "Every public entity of the =gpr_optim= module in",
        "=fortran/gpr_optim.f90=, with the dummy-argument declarations as the",
        "source states them. The [[file:bindings/fortran.org][Fortran module]] page",
        "covers error handling, oracle failures and compiler requirements;",
        "[[file:../tutorials/fortran.org][the Fortran tutorial]] trains a model step by step.",
        "",
        "* Derived types",
        "",
    ]
    for name, attrs, comment, comps, bindings in derived_types(lines, public):
        out.append(f"** ~{name}~")
        out.append("")
        if comment:
            out.append(org(comment) + ("" if comment.endswith(".") else "."))
            out.append("")
        if "bind(c)" in attrs.lower().replace(" ", ""):
            out.append("=bind(C)=; the components follow the C struct in field order.")
            out.append("")
        if comps:
            out.append(SRC_BLOCK)
            out += [c for c, _ in comps]
            out.append("#+end_src")
            out.append("")
        if bindings:
            out.append("| Binding | Implementation |")
            out.append("|---------+----------------|")
            for binding, impl in bindings:
                out.append(f"| ~%{binding}~ | ~{impl}~ |")
            out.append("")
            for binding, impl in bindings:
                if impl in procs:
                    out.append(f"*** ~%{binding}~")
                    out.append("")
                    note = procs[impl][4]
                    if note:
                        out.append(org(note))
                        out.append("")
                    out.append(SRC_BLOCK)
                    out += signature(impl, procs[impl])
                    out.append("#+end_src")
                    out.append("")
    callbacks = [n for n in public if n.endswith("_interface")]
    if callbacks:
        out += ["* Callback interfaces", ""]
        out.append("Abstract interfaces for the procedures a search calls back.")
        out.append("")
        for name, block in interface_blocks(text, callbacks):
            out.append(f"** ~{name}~")
            out.append("")
            out.append(SRC_BLOCK)
            out.append(block)
            out.append("#+end_src")
            out.append("")
    out += ["* Module procedures", ""]
    type_names = {t[0] for t in derived_types(lines, public)}
    for name in public:
        if name in type_names or name in callbacks or name.startswith("GPR_"):
            continue
        if name not in procs:
            continue
        out.append(f"** ~{name}~")
        out.append("")
        if procs[name][4]:
            out.append(org(procs[name][4]))
            out.append("")
        out.append(SRC_BLOCK)
        out += signature(name, procs[name])
        out.append("#+end_src")
        out.append("")
    out += ["* Named constants", ""]
    for title, values in constants(lines):
        out.append(f"** {org(title).rstrip('.')}")
        out.append("")
        out.append("| Name | Value |")
        out.append("|------+-------|")
        for name, value in values:
            out.append(f"| ~{name}~ | {value} |")
        out.append("")
    missing = [
        n
        for n in public
        if n not in procs
        and n not in type_names
        and n not in callbacks
        and not n.startswith("GPR_")
        and not re.search(rf"parameter,\s*public\s*::\s*{n}\b", text)
    ]
    if missing:
        raise SystemExit("unresolved public names: " + ", ".join(missing))
    return "\n".join(out).rstrip() + "\n"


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
    page = render(SOURCE.read_text())
    if args.check:
        if not PAGE.exists() or PAGE.read_text() != page:
            print(
                f"{PAGE.relative_to(ROOT)} is stale; run "
                "python scripts/gen_fortran_reference.py --write",
                file=sys.stderr,
            )
            return 1
        print("Fortran API page matches fortran/gpr_optim.f90")
        return 0
    PAGE.write_text(page)
    print(f"wrote {PAGE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
