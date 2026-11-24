#!/usr/bin/env python3
"""Fail when a function of the C API is not documented.

abi/gpr_optim_c.symbols lists every exported function and is checked
against the header by scripts/check_c_abi.py. A function reaches a release
only when all three of these hold:

1. docs/orgmode/reference/bindings/c.org names it.
2. docs/orgmode/reference/bindings/c_functions.org has one row for it with
   five filled cells: purpose, units and extents, ownership and failure.
3. gpr/capi/gpr_optim_c.h gives its declaration a documentation comment.

The check also reports a row for a name that the symbol list does not hold.
It reads text files and needs only the standard library.

    check_c_api_reference.py              check the repository
    check_c_api_reference.py --self-test  run the checks on built-in samples
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = ROOT / "abi" / "gpr_optim_c.symbols"
HEADER = ROOT / "gpr" / "capi" / "gpr_optim_c.h"
HPP_HEADER = ROOT / "gpr" / "capi" / "gpr_optim.hpp"
BINDINGS = ROOT / "docs" / "orgmode" / "reference" / "bindings"
PAGE = BINDINGS / "c.org"
TABLES = BINDINGS / "c_functions.org"

COLUMNS = ("Function", "Purpose", "Units and extents", "Ownership", "Failure")


def symbols(text: str) -> list[str]:
    names = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("abi "):
            continue
        names.append(line)
    return names


def undocumented_in_page(names: list[str], page: str) -> list[str]:
    return [
        name
        for name in names
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", page)
    ]


def table_rows(text: str) -> dict[str, list[list[str]]]:
    """Rows of the function tables, keyed by the function name."""
    rows: dict[str, list[list[str]]] = {}
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        match = re.fullmatch(r"=(gpr_[A-Za-z0-9_]+)=", cells[0])
        if match:
            rows.setdefault(match.group(1), []).append(cells)
    return rows


def table_problems(names: list[str], text: str) -> list[str]:
    rows = table_rows(text)
    problems = []
    for name in names:
        found = rows.get(name, [])
        if not found:
            problems.append(f"{name}: no row in c_functions.org")
        elif len(found) > 1:
            problems.append(f"{name}: {len(found)} rows in c_functions.org")
        else:
            cells = found[0]
            if len(cells) != len(COLUMNS):
                problems.append(f"{name}: {len(cells)} cells, expected {len(COLUMNS)}")
            else:
                for title, cell in zip(COLUMNS, cells):
                    if not cell:
                        problems.append(f"{name}: empty {title} cell")
    known = set(names)
    for name in rows:
        if name not in known:
            problems.append(f"{name}: row for a function that the symbol list lacks")
    return problems


def blank_comments(text: str) -> str:
    """Text with comments and preprocessor lines replaced by spaces, so that
    offsets and line breaks stay those of the original."""

    def blank(match: re.Match[str]) -> str:
        return re.sub(r"[^\n]", " ", match.group(0))

    text = re.sub(r"/\*.*?\*/", blank, text, flags=re.S)
    text = re.sub(r"//[^\n]*", blank, text)
    return re.sub(r"(?m)^[ \t]*#[^\n]*(?:\\\n[^\n]*)*", blank, text)


def header_problems(names: list[str], header: str) -> list[str]:
    """Functions whose declaration has no /** */ comment before it."""
    blanked = blank_comments(header)
    problems = []
    for name in names:
        match = re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(", blanked)
        if match is None:
            problems.append(f"{name}: no declaration in the header")
            continue
        start = max(
            blanked.rfind(";", 0, match.start()),
            blanked.rfind("}", 0, match.start()),
            blanked.rfind("{", 0, match.start()),
        )
        begin = start + 1
        while begin < match.start() and blanked[begin].isspace():
            begin += 1
        before = header[:begin].rstrip()
        if not before.endswith("*/"):
            problems.append(f"{name}: no documentation comment in the header")
            continue
        comment_start = before.rfind("/*")
        if not before[comment_start:].startswith("/**"):
            problems.append(f"{name}: the comment before it is not a /** */ comment")
    return problems


def header_doc_comments(names: list[str], header: str) -> dict[str, str]:
    """Map each C function name to its /** */ doc comment when present."""
    blanked = blank_comments(header)
    docs: dict[str, str] = {}
    for name in names:
        match = re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(", blanked)
        if match is None:
            continue
        start = max(
            blanked.rfind(";", 0, match.start()),
            blanked.rfind("}", 0, match.start()),
            blanked.rfind("{", 0, match.start()),
        )
        begin = start + 1
        while begin < match.start() and blanked[begin].isspace():
            begin += 1
        before = header[:begin].rstrip()
        if not before.endswith("*/"):
            continue
        comment_start = before.rfind("/*")
        if before[comment_start:].startswith("/**"):
            docs[name] = before[comment_start:]
    return docs


def header_abi_version(header: str) -> tuple[int, int] | None:
    maj = re.search(r"^[ \t]*#define\s+GPR_C_ABI_MAJOR\s+(\d+)\b", header, re.M)
    min_ = re.search(r"^[ \t]*#define\s+GPR_C_ABI_MINOR\s+(\d+)\b", header, re.M)
    if not maj or not min_:
        return None
    return int(maj.group(1)), int(min_.group(1))


def abi_consistency_problems(
    names: list[str],
    header: str,
    page: str,
    table_text: str,
    hpp: str | None = None,
) -> list[str]:
    """Verify header ABI macros, C++ wrapper @brief, and docs tables agree."""
    problems: list[str] = []
    abi = header_abi_version(header)
    if abi is None:
        return ["gpr_optim_c.h: missing GPR_C_ABI_MAJOR or GPR_C_ABI_MINOR"]
    abi_str = f"{abi[0]}.{abi[1]}"

    if hpp is not None:
        hpp_m = re.search(r"@brief\b[^\n]*\(ABI\s+(\d+\.\d+)\)", hpp)
        if hpp_m is None:
            problems.append("gpr_optim.hpp: @brief does not state (ABI MAJOR.MINOR)")
        elif hpp_m.group(1) != abi_str:
            problems.append(
                f"gpr_optim.hpp: @brief states ABI {hpp_m.group(1)}, "
                f"header defines {abi_str}"
            )

    history_rows: dict[tuple[int, int], str] = {}
    for line in page.splitlines():
        m = re.match(r"^\|\s*(\d+)\.(\d+)\s*\|(.*)\|$", line.strip())
        if m:
            ver = (int(m.group(1)), int(m.group(2)))
            history_rows[ver] = m.group(3)
    if abi not in history_rows:
        problems.append(f"c.org: ABI history table lacks row for {abi_str}")
    for ver in sorted(history_rows):
        if ver > abi:
            problems.append(
                f"c.org: ABI history table lists {ver[0]}.{ver[1]} "
                f"above header ABI {abi_str}"
            )

    docs = header_doc_comments(names, header)
    rows = table_rows(table_text)
    known = set(names)
    doc_abis: dict[str, set[str]] = {}
    table_abis: dict[str, set[str]] = {}

    for name in names:
        d_abis = set(re.findall(r"ABI\s+(\d+\.\d+)", docs.get(name, "")))
        found = rows.get(name, [])
        t_abis: set[str] = set()
        if len(found) == 1 and len(found[0]) == len(COLUMNS):
            t_abis = set(re.findall(r"ABI\s+(\d+\.\d+)", found[0][1]))
        doc_abis[name] = d_abis
        table_abis[name] = t_abis

        if d_abis and t_abis and d_abis != t_abis:
            problems.append(
                f"{name}: header doc ABI {sorted(d_abis)} disagrees with "
                f"c_functions.org ABI {sorted(t_abis)}"
            )
        if abi_str in d_abis and abi_str not in t_abis:
            problems.append(
                f"{name}: gpr_optim_c.h states ABI {abi_str}, but "
                f"c_functions.org omits ABI {abi_str}"
            )
        for ver_str in sorted(d_abis | t_abis):
            ver_t = tuple(int(x) for x in ver_str.split("."))
            if ver_t > abi:
                problems.append(
                    f"{name}: documents ABI {ver_str} above header ABI {abi_str}"
                )

    for sym in re.findall(r"=(gpr_[A-Za-z0-9_]+)=", history_rows.get(abi, "")):
        if sym.endswith("_t"):
            if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(sym)}(?![A-Za-z0-9_])", header):
                problems.append(
                    f"c.org: ABI {abi_str} history row names unknown type {sym}"
                )
            continue
        if sym not in known:
            problems.append(
                f"c.org: ABI {abi_str} history row names unknown function {sym}"
            )
            continue
        if abi_str not in doc_abis.get(sym, set()):
            problems.append(
                f"c.org: ABI {abi_str} history row names {sym}, but "
                f"gpr_optim_c.h lacks ABI {abi_str}"
            )
        if abi_str not in table_abis.get(sym, set()):
            problems.append(
                f"c.org: ABI {abi_str} history row names {sym}, but "
                f"c_functions.org lacks ABI {abi_str}"
            )

    summary_tag_re = re.compile(
        r"=(gpr_[A-Za-z0-9_]+)=(?:\s+and\s+=(gpr_[A-Za-z0-9_]+)=)?\s*\(ABI\s+(\d+\.\d+)\)"
    )
    for line in page.splitlines():
        if not line.startswith("|") or "=gpr_" not in line:
            continue
        for fn1, fn2, ver_str in summary_tag_re.findall(line):
            ver_t = tuple(int(x) for x in ver_str.split("."))
            for fn in (fn1, fn2):
                if not fn:
                    continue
                if ver_t > abi:
                    problems.append(
                        f"c.org: {fn} tagged ABI {ver_str} above header ABI {abi_str}"
                    )
                if doc_abis.get(fn) and ver_str not in doc_abis[fn]:
                    problems.append(
                        f"c.org: {fn} tagged ABI {ver_str}, header doc has "
                        f"{sorted(doc_abis[fn])}"
                    )
                if table_abis.get(fn) and ver_str not in table_abis[fn]:
                    problems.append(
                        f"c.org: {fn} tagged ABI {ver_str}, c_functions.org has "
                        f"{sorted(table_abis[fn])}"
                    )

    return problems


def check(
    symbol_text: str,
    page: str,
    table_text: str,
    header: str,
    hpp: str | None = None,
) -> dict[str, list[str]]:
    names = symbols(symbol_text)
    duplicates = [n for n, c in Counter(names).items() if c > 1]
    return {
        "symbol list": [f"{n}: listed twice" for n in duplicates],
        "c.org": [f"{n}: not named" for n in undocumented_in_page(names, page)],
        "c_functions.org": table_problems(names, table_text),
        "gpr_optim_c.h": header_problems(names, header),
        "ABI consistency": abi_consistency_problems(
            names, header, page, table_text, hpp
        ),
    }


def report(problems: dict[str, list[str]], count: int) -> int:
    failed = 0
    for where, items in problems.items():
        if items:
            failed += len(items)
            print(f"{where}: {len(items)} problem(s)")
            for item in items:
                print(f"  {item}")
    if failed:
        return 1
    print(f"C reference documents all {count} functions of {SYMBOLS.name}")
    return 0


SAMPLE_HEADER = """\
#ifdef __cplusplus
extern "C" {
#endif
/** @brief Documented. */
int gpr_ok(int x);
/* A plain comment is not a documentation comment. */
int gpr_plain(int x);
int gpr_bare(int x);

/**
 * @brief Documented over a line break.
 */
GPR_API int
gpr_wrapped(int x);
#ifdef __cplusplus
}
#endif
"""

SAMPLE_TABLE = """\
| Function | Purpose | Units and extents | Ownership | Failure |
|----------+---------+-------------------+-----------+---------|
| =gpr_ok= | a | b | c | d |
| =gpr_plain= | a | b | c | d |
| =gpr_bare= | a | | c | d |
| =gpr_stale= | a | b | c | d |
"""


def self_test() -> int:
    names = ["gpr_ok", "gpr_plain", "gpr_bare", "gpr_wrapped"]
    got = header_problems(names, SAMPLE_HEADER)
    want = [
        "gpr_plain: the comment before it is not a /** */ comment",
        "gpr_bare: no documentation comment in the header",
    ]
    if got != want:
        print(f"header check: got {got}, want {want}")
        return 1
    got = table_problems(names, SAMPLE_TABLE)
    want = [
        "gpr_bare: empty Units and extents cell",
        "gpr_wrapped: no row in c_functions.org",
        "gpr_stale: row for a function that the symbol list lacks",
    ]
    if got != want:
        print(f"table check: got {got}, want {want}")
        return 1
    if undocumented_in_page(names, "gpr_ok gpr_okay") != [
        "gpr_plain",
        "gpr_bare",
        "gpr_wrapped",
    ]:
        print("page check: a prefix of a longer name must not count")
        return 1

    abi_header = """\
#define GPR_C_ABI_MAJOR 1
#define GPR_C_ABI_MINOR 2
/** @brief Existing function (ABI 1.1). */
int gpr_old(int x);
/** @brief New function (ABI 1.2). */
int gpr_new(int x);
"""
    abi_hpp_ok = " * @brief Wrapper (ABI 1.2).\n"
    abi_hpp_stale = " * @brief Wrapper (ABI 1.1).\n"
    abi_page_ok = (
        "| Group | =gpr_new= (ABI 1.2) |\n"
        "| 1.2   | =gpr_new= added. |\n"
    )
    abi_page_stale = (
        "| Group | =gpr_new= (ABI 1.1) |\n"
        "| 1.2   | =gpr_new= added. |\n"
    )
    abi_table_ok = (
        "| Function | Purpose | Units and extents | Ownership | Failure |\n"
        "| =gpr_old= | Old (ABI 1.1). | a | b | c |\n"
        "| =gpr_new= | New (ABI 1.2). | a | b | c |\n"
    )
    abi_table_missing_tag = (
        "| Function | Purpose | Units and extents | Ownership | Failure |\n"
        "| =gpr_old= | Old (ABI 1.1). | a | b | c |\n"
        "| =gpr_new= | New. | a | b | c |\n"
    )
    if abi_consistency_problems(
        ["gpr_old", "gpr_new"], abi_header, abi_page_ok, abi_table_ok, abi_hpp_ok
    ):
        print("abi check: valid sample failed")
        return 1
    stale_hpp_err = abi_consistency_problems(
        ["gpr_old", "gpr_new"], abi_header, abi_page_ok, abi_table_ok, abi_hpp_stale
    )
    if not any("gpr_optim.hpp" in e and "1.1" in e for e in stale_hpp_err):
        print(f"abi check: stale hpp not caught: {stale_hpp_err}")
        return 1
    missing_tag_err = abi_consistency_problems(
        ["gpr_old", "gpr_new"],
        abi_header,
        abi_page_ok,
        abi_table_missing_tag,
        abi_hpp_ok,
    )
    if not any("gpr_new" in e and "c_functions.org" in e for e in missing_tag_err):
        print(f"abi check: missing table ABI tag not caught: {missing_tag_err}")
        return 1
    stale_page_err = abi_consistency_problems(
        ["gpr_old", "gpr_new"], abi_header, abi_page_stale, abi_table_ok, abi_hpp_ok
    )
    if not any("c.org" in e and "gpr_new" in e for e in stale_page_err):
        print(f"abi check: stale c.org tag not caught: {stale_page_err}")
        return 1

    print("check_c_api_reference self-test passed")
    return 0


def main(argv: list[str]) -> int:
    if argv[1:] == ["--self-test"]:
        return self_test()
    symbol_text = SYMBOLS.read_text(encoding="utf-8")
    problems = check(
        symbol_text,
        PAGE.read_text(encoding="utf-8"),
        TABLES.read_text(encoding="utf-8"),
        HEADER.read_text(encoding="utf-8"),
        HPP_HEADER.read_text(encoding="utf-8"),
    )
    return report(problems, len(symbols(symbol_text)))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
